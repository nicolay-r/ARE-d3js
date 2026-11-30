import logging
import math
from collections.abc import Iterable

from arekit.common.data.storages.base import BaseRowsStorage

logger = logging.getLogger(__name__)

# Pandas reads a blank cell back as NaN and may store the column as float.
_BLANK_LABELS = {"", "none", "nan", "null", "<na>", "n/a", "na"}


class IntPredictProvider(object):
    """ Writes one integer label per sample, under `label_uint`. """

    @staticmethod
    def _to_uint(value):
        """ Cast a model reply to a class id.

        A reply that is not an integer is unclassified. Callers keep the
        sample and store ``None`` so one bad answer does not stop the batch.
        """
        if isinstance(value, bool) or value is None:
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            if math.isnan(value) or value != int(value):
                return None
            return int(value)

        text = str(value).strip().strip("\"'")
        if text.lower() in _BLANK_LABELS:
            return None
        try:
            return int(text)
        except ValueError:
            pass
        try:
            number = float(text)
        except ValueError:
            return None
        if math.isnan(number) or number != int(number):
            return None
        return int(number)

    @staticmethod
    def handle_iter(data_it):
        assert(isinstance(data_it, Iterable))

        for sample_id, label in data_it:
            parsed = IntPredictProvider._to_uint(label)
            if parsed is None:
                logger.warning(
                    "Unclassified label for sample %s, left blank: %s",
                    sample_id, str(label)[:160])
            yield [sample_id, parsed]

    @staticmethod
    def iter_from_storage(predict_data, keep_ind=True):
        assert(isinstance(predict_data, BaseRowsStorage))

        for res_ind, row in predict_data:
            label = IntPredictProvider._to_uint(row["label_uint"])
            if keep_ind:
                yield res_ind, label
            else:
                yield label
