import asyncio
import json
import logging
import os
from os.path import basename, join
from threading import Lock

from arekit.common.pipeline.base import BasePipelineLauncher
from arekit.common.pipeline.context import PipelineContext
from arelight.pipelines.launcher import InDepthPipelineLauncher
from arelight.arekit.api.data_type import DataType
from arelight.pipelines.opinions import opinion_from_row
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from arelight.api import create_inference_pipeline
from arelight.arekit.samples_io import CustomSamplesIO
from arelight.backend.d3js.relations_graph_operations import OP_DIFFERENCE, OP_INTERSECTION, OP_UNION
from arelight.backend.d3js.utils_graph import load_graph
from arelight.pipelines.demo.labels.formatter import CustomLabelsFormatter
from demo.csv_pd import PandasCsvReader
from demo.label_scaler import CustomLabelScaler
from demo.d3js_graphs import D3jsGraphsBackendPipelineItem
from demo.d3js_operations import D3jsGraphOperationsBackendPipelineItem
from arelight.readers.sqlite import SQliteReader
from arelight.run.infer import create_infer_parser, create_sentence_parser
from arelight.run.utils import merge_dictionaries
from arelight.utils import get_event_loop, init_provider

from demo.rows import iter_rows_from_files
from arelight.run.utils_logger import TqdmToLogger

from arelight_preset import CONSTANT_INFER_IGNORE_PARAMS, CONSTANT_INFER_PARAMS, PROVIDERS_DIR, UI_INFER_PRESETS
from utils import CUR_DIR, do_format, extract, setup_preset


DEMO_DIR = join(CUR_DIR, "demo")
load_dotenv(join(DEMO_DIR, ".env"))

_status_lock = Lock()
_OUTPUT_DIR = join(CUR_DIR, CONSTANT_INFER_PARAMS["output_template"])
data_status_file = join(_OUTPUT_DIR, "data_status.json")

SETTINGS = {
    "path_to_raw_data": join(CUR_DIR, "raw_data"),
    "path_to_force_data": join(_OUTPUT_DIR, "force"),
    "path_to_radial_data": join(_OUTPUT_DIR, "radial"),
    "arelight_const_args": {**CONSTANT_INFER_PARAMS, "output_template": _OUTPUT_DIR},
    "arelight_args": {
        k: do_format(v, is_check=False)
        for k, v in extract(create_infer_parser(), args=[])["schema"].items()
        if k not in CONSTANT_INFER_PARAMS and k not in CONSTANT_INFER_IGNORE_PARAMS
    },
    "port": None,
}


def _empty_data_status():
    return {"server": {"port": 8000}, "data": {}}


def _ensure_data_status():
    os.makedirs(os.path.dirname(data_status_file) or ".", exist_ok=True)
    if os.path.isfile(data_status_file):
        return
    with open(data_status_file, "w") as handle:
        json.dump(_empty_data_status(), handle, indent=4)


def _load_data_status():
    _ensure_data_status()
    with open(data_status_file, "r") as handle:
        return json.load(handle)


def _save_data_status(data_status):
    os.makedirs(os.path.dirname(data_status_file) or ".", exist_ok=True)
    with open(data_status_file, "w") as handle:
        json.dump(data_status, handle, indent=4)


_ensure_data_status()
SETTINGS["port"] = _load_data_status()["server"]["port"]

setup_preset(predefined_args=SETTINGS["arelight_args"], preset=UI_INFER_PRESETS["russian"],
             ignored_params=CONSTANT_INFER_IGNORE_PARAMS)
_writer_choices = SETTINGS["arelight_args"].get("inference_writer", {}).get("list")
if isinstance(_writer_choices, list) and "sqlite3" not in _writer_choices:
    _writer_choices.append("sqlite3")

_PREDICT_TABLE = "predict"
_SQLITE_WRITERS = {"sqlite", "sqlite3"}

app = FastAPI(title="ARElight")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs(SETTINGS["path_to_raw_data"], exist_ok=True)


def _output_dir():
    return SETTINGS["arelight_const_args"]["output_template"]


def _opt(options, key, default=None):
    if key not in options:
        return default
    value = options[key]
    if value is None:
        return default
    if isinstance(value, str) and value.strip() in ("", "None", "null"):
        return default
    return value


def _opt_int(options, key, default=None):
    value = _opt(options, key, None)
    if value is None:
        return default
    return int(value)


with open(join(DEMO_DIR, "attitude.json"), encoding="utf-8") as handle:
    _ATTITUDE = json.load(handle)


def _labels_scaler(labels_fmt):
    """ Map the attitude prompt integers onto label objects for the graph. """
    return CustomLabelScaler(**{
        name: int(value)
        for name, value in (item.split(":") for item in labels_fmt.split(","))
    })


def _is_sqlite_writer(kind):
    return str(kind) in _SQLITE_WRITERS


def _predict_output(options, log_out):
    """ Writer, reader, and file extension for the selected inference output. """
    provider = init_provider(join(PROVIDERS_DIR, "int_predict.py"))
    kind = _opt(options, "inference_writer", "tsv")
    if _is_sqlite_writer(kind):
        return {
            "writer": init_provider(
                join(PROVIDERS_DIR, "sqlite3_writer.py"),
                table_name=_PREDICT_TABLE,
                log_out=log_out),
            "reader": init_provider(
                join(PROVIDERS_DIR, "sqlite3_reader.py"),
                table_name=_PREDICT_TABLE),
            "provider": provider,
        }, ".sqlite"
    return {"writer": "tsv", "provider": provider}, ".tsv.gz"


def inference_api_key():
    """ API key from API_TOKEN in the environment, loaded from demo/.env. """
    token = os.environ.get("API_TOKEN")
    if token is None or token.strip() in ("", "None", "null"):
        return None
    return token.strip()


_PROVIDER_ALIASES = {"googletrans_402.py": "gt_402.py"}


def provider_path(value):
    """ Resolve a provider script from this project's demo/providers directory. """
    if value is None:
        return None
    text = str(value)
    name = _PROVIDER_ALIASES.get(basename(text), basename(text))
    candidate = join(PROVIDERS_DIR, name)
    if os.path.isfile(candidate):
        return candidate
    if os.path.isfile(text):
        return text
    return text


def stored_upload_name(filename):
    base = basename(filename).replace(" ", "")
    lower = base.lower()
    for ext in (".txt", ".csv", ".zip"):
        if lower.endswith(ext):
            return base[:-len(ext)], base
    return base, base


def generate_ARELIGHT_PARAMETERS():
    html_code = ""
    for parameter_name, parameter_info in SETTINGS["arelight_args"].items():
        if "const" in parameter_info:
            html_code += f"""
            <small class="form-text text-muted">{parameter_name}:</small>
            <input type="text" class="form-control" disabled="disabled" name="{parameter_name}" value="{parameter_info['const']}">"""
        elif "list" in parameter_info:
            html_code += f"""
            <small class="form-text text-muted">{parameter_name}:</small>
            <select class="form-control" name="{parameter_name}">"""
            for option in parameter_info["list"]:
                html_code += f"""<option value="{option}">{option}</option>"""
            html_code += """</select>"""
        elif "check" in parameter_info:
            html_code += f"""
            <small class="form-text text-muted">{parameter_name}:</small>"""
            for option in parameter_info["check"]:
                html_code += f"""
                <div class="form-check">
                    <input class="form-check-input" type="checkbox" name="{parameter_name}" value="{option}" id="{option}" checked>
                    <label class="form-check-label" for="{option}"><span class="grey-text">{option}</span></label>
                </div>
                """
        elif "field" in parameter_info:
            html_code += f"""
            <small class="form-text text-muted">{parameter_name}:</small>
            <input class="form-control" type="number" name="{parameter_name}" value="{parameter_info['field']}">"""
    return html_code


def __read_template(name):
    with open(join(DEMO_DIR, name), "r") as handle:
        return handle.read()


def __get_html_template__():
    return (__read_template("template.html")
            .replace("<!--ARELIGHT ARGUMENTS-->", generate_ARELIGHT_PARAMETERS())
            .replace("<---SERVER-PORT--->", str(SETTINGS["port"])))


def __set_data_status__(filename, data):
    filename = basename(filename)
    with _status_lock:
        data_status = _load_data_status()
        data_status["data"][filename] = data
        _save_data_status(data_status)


def __get_data_status__(filename):
    filename = basename(filename)
    with _status_lock:
        return _load_data_status()["data"][filename]


def __update_data_status__(filename, status):
    filename = basename(filename)
    data = __get_data_status__(filename)
    data["data_status"] = status
    __set_data_status__(filename, data)


def get_all_data_status():
    with _status_lock:
        return _load_data_status()["data"]


def _graph_path(name):
    filename = basename(name)
    if not filename.endswith(".json"):
        filename += ".json"
    return join(SETTINGS["path_to_force_data"], filename)


def run_operation(path_a, path_b, operation, collection_name, description):
    label_names = SETTINGS["arelight_const_args"]["d3js_label_names"]
    label_fmt = {a: v for a, v in map(lambda item: item.split(":"), label_names.split(","))}
    yield from InDepthPipelineLauncher.run(
        pipeline=[D3jsGraphOperationsBackendPipelineItem()],
        pipeline_ctx=PipelineContext({
            "result": [None],
            "labels_formatter": CustomLabelsFormatter(**label_fmt),
            "d3js_graph_output_dir": _output_dir(),
            "d3js_collection_description": description,
            "d3js_graph_a": load_graph(path_a),
            "d3js_graph_b": load_graph(path_b),
            "d3js_graph_operations": operation,
            "d3js_collection_name": collection_name,
        }))


def _combine_graphs(names, label, progress=None):
    paths = [_graph_path(name) for name in names]
    if len(paths) == 1:
        return paths[0]
    if progress is not None:
        progress("Combining {0}".format("+".join(names)))
    current = paths[0]
    for nxt in paths[1:]:
        for _ in run_operation(current, nxt, OP_UNION, label, label):
            pass
        current = _graph_path(label)
    return current


class _ProgressLogHandler(logging.Handler):

    def __init__(self, callback):
        super(_ProgressLogHandler, self).__init__()
        self._callback = callback

    def emit(self, record):
        message = record.getMessage().strip()
        if message:
            self._callback(message)


def _sse(event, payload):
    return "event: {event}\ndata: {data}\n\n".format(
        event=event, data=json.dumps(payload, ensure_ascii=False))


def run_inference(filepath, options, progress=None):
    """ Run sampling, attitude inference and the D3.js graph backend on one file. """
    def report(message):
        if progress is not None:
            progress(message)

    try:
        consts = SETTINGS["arelight_const_args"]
        collection_name = basename(filepath)
        for ext in (".txt", ".csv", ".zip"):
            if collection_name.lower().endswith(ext):
                collection_name = collection_name[:-len(ext)]
                break
        output_dir = _output_dir()
        os.makedirs(output_dir, exist_ok=True)

        logger = logging.getLogger("arelight")
        logger.handlers.clear()
        logger.setLevel(logging.INFO)
        logger.propagate = False
        if progress is not None:
            logger.addHandler(_ProgressLogHandler(progress))
        report("Running {0}".format(collection_name))

        ner_types = _opt(options, "ner_types")
        ner_type_set = None if ner_types is None else set(str(ner_types).split("|"))

        translate_provider = provider_path(_opt(options, "translate_provider"))
        translate_text = _opt(options, "translate_text")
        event_loop = get_event_loop()
        translator_args = None
        if translate_provider and translate_text and ":" in str(translate_text):
            src, dest = str(translate_text).split(":", 1)
            translator_args = {
                "provider": translate_provider,
                "src": src,
                "dest": dest,
            }

        parser_spec = str(_opt(options, "sentence_parser", "nltk:english"))
        parser_framework, parser_language = parser_spec.split(":", 1)
        if parser_framework == "nltk":
            sentence_parser = {
                "provider": (join(DEMO_DIR, "nltk_provider.py"), {"language": parser_language}),
            }
        else:
            sentence_parser = create_sentence_parser(framework=parser_framework, language=parser_language)

        collection_target_func = lambda data_type: join(
            output_dir, "-".join([collection_name, data_type.name.lower()]))

        def named_rows():
            for index, row in enumerate(iter_rows_from_files(
                    files_iter=[filepath],
                    csv_sep=_opt(options, "csv_sep", ","),
                    csv_column=_opt(options, "csv_column", "text"))):
                row["id"] = ":".join([collection_name, str(index)])
                yield row

        tqdm_log_out = TqdmToLogger(logger)
        writer_args, predict_extension = _predict_output(options, tqdm_log_out)
        inference_writer = writer_args.get("writer", "tsv")
        predict_reader = PandasCsvReader(compression="infer") if isinstance(inference_writer, str) else writer_args["reader"]
        pipeline, settings = create_inference_pipeline(
            rows_iter=named_rows(),
            sampling_args={
                "terms_per_context": _opt_int(options, "terms_per_context", 50),
                "docs_limit": _opt_int(options, "docs_limit", None),
                "synonyms_filepath": _opt(options, "synonyms_filepath"),
                "parser": sentence_parser,
                "collection_target_func": collection_target_func,
            },
            predict_filepath=join(output_dir, "-".join([collection_name, "test"])) + predict_extension,
            translator_args=translator_args,
            ner_args={
                "provider": (provider_path(_opt(options, "ner_provider")),
                             {"model": _opt(options, "ner_model_name")}),
                "obj_filter": None if ner_type_set is None else (
                    lambda s_obj, accepted=ner_type_set: s_obj.ObjectType in accepted),
                "chunk_limit": 128,
            },
            inference_args={
                "provider": (provider_path(_opt(options, "inference_filename")),
                             {"model_name": _opt(options, "inference_model_name")}),
                "settings": {
                    "schema": _ATTITUDE["schema"],
                    "labels_fmt": _ATTITUDE["labels_fmt"],
                },
            },
            tqdm_log_out=tqdm_log_out,
            batch_size=_opt_int(options, "batch_size", 1),
            event_loop=event_loop,
        )
        label_names = consts["d3js_label_names"]
        label_fmt = {a: v for a, v in map(lambda item: item.split(":"), label_names.split(","))}
        settings.append({
            "labels_scaler": _labels_scaler(_ATTITUDE["labels_fmt"]),
            "labels_formatter": CustomLabelsFormatter(**label_fmt),
            "d3js_collection_name": collection_name,
            "d3js_collection_description": collection_name,
            "d3js_graph_output_dir": output_dir,
            "predict_reader": predict_reader,
        })

        def on_progress(done, total, stage, index, batch_count):
            if progress is None:
                return
            progress({
                "stage": stage,
                "index": index,
                "batch_count": batch_count,
                "done": 0 if done is None else done,
                "total": 0 if total is None else total,
            })

        report("Sampling and inference")
        pipeline_ctx = PipelineContext(merge_dictionaries(settings))
        for _ in InDepthPipelineLauncher.run(
                pipeline=pipeline,
                pipeline_ctx=pipeline_ctx,
                src_key="doc_ids",
                batch_size=pipeline_ctx.provide("batch_size"),
                item_progress=on_progress):
            pass
        on_progress(0, 1, "graphs", 0, 1)
        BasePipelineLauncher.run(
            pipeline=[
                D3jsGraphsBackendPipelineItem(graph_min_links=1, weights=True),
                D3jsGraphOperationsBackendPipelineItem(),
            ],
            pipeline_ctx=pipeline_ctx,
            has_input=False)
        on_progress(1, 1, "graphs", 0, 1)
        report("Graphs saved for {0}".format(collection_name))
        __update_data_status__(collection_name, "completed")
        return collection_name
    except Exception as exc:
        stem, _ = stored_upload_name(filepath)
        try:
            __update_data_status__(stem, f"error: {exc}")
        except Exception:
            logging.getLogger("arelight").exception("Failed to record inference error")
        raise


def _load_graph_response(folder, file_name):
    if not file_name:
        return None
    path = join(folder, basename(file_name) + ".json")
    if not os.path.exists(path):
        return JSONResponse({"error": "File not found"}, status_code=404)
    with open(path, "r") as handle:
        return json.load(handle)


@app.api_route("/file_status", methods=["GET", "POST"])
async def get_file_status(request: Request, file: str = None):
    file = file or request.query_params.get("file")
    if not file:
        return JSONResponse({"error": "Key is missing"}, status_code=400)
    try:
        return {"data": __get_data_status__(file)}
    except KeyError:
        return JSONResponse({"error": "File not found"}, status_code=404)


@app.api_route("/available_files", methods=["GET", "POST"])
async def get_all_file_names():
    return list(map(basename, get_all_data_status().keys()))


_GRAPH_LAYOUTS = {
    "force": "path_to_force_data",
    "radial": "path_to_radial_data",
}

_GRAPH_MISSING = {
    "force": {"graph": {"nodes": [{"id": "DATASET NOT EXIST", "c": 1}], "links": []}},
    "radial": [{"w": 0.5, "imports": [], "name": "DATASET NOT EXIST"}],
}


@app.api_route("/get_graph_data", methods=["GET", "POST"])
async def get_graph_data(request: Request, file: str = None, layout: str = None):
    file_name = file or request.query_params.get("file")
    layout = layout or request.query_params.get("layout")
    if request.method == "POST":
        payload = await request.json()
        file_name = payload.get("file", file_name)
        layout = payload.get("layout", layout)
    folder_key = _GRAPH_LAYOUTS.get(layout)
    if folder_key is None:
        return JSONResponse({"error": "Unknown layout"}, status_code=400)
    loaded = _load_graph_response(SETTINGS[folder_key], file_name)
    if isinstance(loaded, JSONResponse):
        return loaded
    if loaded is None:
        return _GRAPH_MISSING[layout]
    if request.method == "POST":
        return {"graph": loaded}
    return loaded


def _detail_record(opinion, labels_fmt, labels_scaler):
    """ Shape a saved opinion into the card the details view renders. """
    label = opinion["label"]
    mapped = None if label is None else labels_scaler.uint_to_label(int(label))
    return {
        "filename": str(opinion["doc_id"]).split(":")[0],
        "text": str(opinion["text"]).split(),
        "s_val": opinion["source"],
        "t_val": opinion["target"],
        "s_type": opinion["source_type"],
        "t_type": opinion["target_type"],
        "label": None if mapped is None else labels_fmt.label_to_str(mapped),
    }


def _iter_saved_opinions(pipeline_ctx):
    """ Read sampled pairs and the labels written for them. """
    predict_storage = pipeline_ctx.provide("predict_reader").read(pipeline_ctx.provide("predict_filepath"))
    samples_io = pipeline_ctx.provide("samples_io")
    samples = samples_io.Reader.read(samples_io.create_target(data_type=DataType.Test))
    labels_by_id = {
        str(row[const.ID]): row["label_uint"]
        for _, row in predict_storage
    }

    for _, sample_row in samples:
        yield opinion_from_row(sample_row, labels_by_id.get(str(sample_row.get(const.ID))))


def _iter_detail_records(sqlite_stem, predict_path, predict_reader, labels_fmt, labels_scaler):
    samples_io = CustomSamplesIO(
        create_target_func=lambda data_type: sqlite_stem,
        reader=SQliteReader(table_name="contents"))
    opinions_it = _iter_saved_opinions(PipelineContext({
        "predict_filepath": predict_path,
        "predict_reader": predict_reader,
        "samples_io": samples_io,
    }))
    for opinion in opinions_it:
        yield _detail_record(opinion, labels_fmt, labels_scaler)


@app.post("/details")
async def get_details(request: Request):
    data = await request.json()
    links = data.get("links") or []
    basis = data.get("basis") or []
    label_names = SETTINGS["arelight_const_args"]["d3js_label_names"]
    label_fmt = {name: value for name, value in (item.split(":") for item in label_names.split(","))}
    labels_fmt = CustomLabelsFormatter(**label_fmt)
    labels_scaler = _labels_scaler(_ATTITUDE["labels_fmt"])
    results = []
    for filename in basis:
        conditions = []
        for link in links:
            conditions.append({
                "s_type": link["source"]["id"].split(".")[0],
                "s_val": link["source"]["id"].split(".")[1],
                "t_type": link["target"]["id"].split(".")[0],
                "t_val": link["target"]["id"].split(".")[1],
                "label": link["sent"],
                "filename": filename,
            })

        try:
            stored_kind = __get_data_status__(filename).get("inference_writer", "tsv")
        except KeyError:
            stored_kind = "tsv"
        sqlite_stem = join(_output_dir(), filename + "-test")
        sqlite_path = sqlite_stem + ".sqlite"
        if _is_sqlite_writer(stored_kind):
            predict_path = sqlite_path
            predict_reader = init_provider(
                join(PROVIDERS_DIR, "sqlite3_reader.py"), table_name=_PREDICT_TABLE)
        else:
            predict_path = sqlite_stem + ".tsv.gz"
            predict_reader = PandasCsvReader(compression="infer")
        if not os.path.exists(sqlite_path) or not os.path.exists(predict_path):
            continue

        def filter_records(record, expected=conditions):
            for condition in expected:
                matched = True
                for key, value in condition.items():
                    actual = record[key]
                    if key == "filename":
                        actual = basename(actual)
                    if value != actual:
                        matched = False
                        break
                if matched:
                    return True
            return False

        results.extend(
            record for record in _iter_detail_records(
                sqlite_stem, predict_path, predict_reader, labels_fmt, labels_scaler)
            if filter_records(record))
    return {"results": results}


def _run_posted_operation(payload, progress=None):
    def report(message):
        if progress is not None:
            progress(message)

    operation = payload["operation"]
    op_name = operation["O"]
    if op_name not in (OP_UNION, OP_INTERSECTION, OP_DIFFERENCE):
        raise ValueError("Unknown operation")
    if not operation.get("A") or not operation.get("B"):
        raise ValueError("Select datasets A and B")

    a_names = [basename(name) for name in operation["A"]]
    b_names = [basename(name) for name in operation["B"]]
    requested = (operation.get("D") or "").replace(" ", "").replace("[OPERATION]", "").replace(".json", "")
    if requested:
        new_name = requested
    else:
        new_name = "__".join(["+".join(a_names), op_name, "+".join(b_names)])

    path_a = _combine_graphs(a_names, "temporary_A", progress)
    path_b = _combine_graphs(b_names, "temporary_B", progress)
    description = "___".join(["+".join(a_names), op_name, "+".join(b_names)])
    report("Running {0} {1}".format(op_name, new_name))
    for _ in run_operation(path_a, path_b, op_name, new_name, description):
        pass
    report("Graphs saved for {0}".format(new_name))
    __set_data_status__(new_name, {"data_status": "completed", "operation": op_name})
    return {"status": "completed", "name": new_name}


async def _read_import(form):
    upload = form.get("file")
    pasted = form.get("text")
    pasted = pasted.strip() if isinstance(pasted, str) else ""
    options = {
        key: form.get(key)
        for key in form.keys()
        if key not in ("file", "text", "dataset_name")
    }
    has_file = upload is not None and getattr(upload, "filename", None)
    if has_file:
        stem, stored = stored_upload_name(upload.filename)
        file_path = join(SETTINGS["path_to_raw_data"], stored)
        payload = await upload.read()
        with open(file_path, "wb") as handle:
            handle.write(payload)
        return file_path, stem, options
    if pasted:
        raw_name = form.get("dataset_name") or "example"
        stem = "".join(ch for ch in str(raw_name) if ch.isalnum() or ch in "-_[]") or "example"
        file_path = join(SETTINGS["path_to_raw_data"], stem + ".txt")
        with open(file_path, "w", encoding="utf-8") as handle:
            handle.write(pasted)
        return file_path, stem, options
    return None


async def _sse_from_thread(func, args, completed):
    """ Run `func(*args, progress=...)` in a thread and yield its events. """
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()

    def progress(message):
        payload = message if isinstance(message, dict) else {"message": message}
        loop.call_soon_threadsafe(queue.put_nowait, ("progress", payload))

    async def work():
        try:
            result = await asyncio.to_thread(func, *args, progress=progress)
            await queue.put(("completed", completed(result)))
        except Exception as exc:
            await queue.put(("error", {"status": "error", "error": str(exc)}))
        finally:
            await queue.put(None)

    task = asyncio.create_task(work())
    while True:
        item = await queue.get()
        if item is None:
            break
        kind, payload = item
        yield _sse(kind, payload)
    await task


@app.post("/stream-with-post")
async def stream_with_post(request: Request):
    """ Stream progress while `run_inference` handles the import form. """
    form = await request.form()
    prepared = await _read_import(form)
    if prepared is None:
        return StreamingResponse(
            iter([_sse("error", {"status": "error", "error": "Write text or attach a file."})]),
            media_type="text/event-stream")

    file_path, stem, options = prepared
    stored = dict(options)
    if "inference_api" in stored:
        stored["inference_api"] = "API_TOKEN" if inference_api_key() else ""
    __set_data_status__(stem, {**stored, "data_status": "processing"})

    def completed(name, fallback=stem):
        collection = name if isinstance(name, str) and name else fallback
        return {"status": "completed", "collection": collection}

    return StreamingResponse(
        _sse_from_thread(run_inference, (file_path, options), completed),
        media_type="text/event-stream")


@app.api_route("/", methods=["GET", "POST"])
async def upload_file(request: Request):
    if request.method == "POST" and "application/json" in request.headers.get("content-type", ""):
        payload = await request.json()
        return StreamingResponse(
            _sse_from_thread(_run_posted_operation, (payload,), lambda result: result),
            media_type="text/event-stream")

    return HTMLResponse(__get_html_template__())


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(SETTINGS["port"]))
