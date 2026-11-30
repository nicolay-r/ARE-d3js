import logging
import os
import sqlite3
from os.path import dirname

from arekit.common.utils import progress_bar_defined

from arelight.predict.writer import BasePredictWriter

logger = logging.getLogger(__name__)


def _quote(name):
    return '"' + str(name).replace('"', '""') + '"'


class SQLite3PredictWriter(BasePredictWriter):
    """ Write one integer label per sample into a SQLite table.

    The file may already hold the sampled rows. Only this table is replaced.
    """

    def __init__(self, table_name="predict", log_out=None):
        super(SQLite3PredictWriter, self).__init__()
        self.__table_name = table_name
        self.__log_out = log_out

    def write(self, header, contents_it, total=None):
        header = self.resolve_header(header)
        folder = dirname(self._target)
        if folder:
            os.makedirs(folder, exist_ok=True)

        table = _quote(self.__table_name)
        columns = ", ".join(
            "{0} {1}".format(_quote(name), "TEXT" if index == 0 else "INTEGER")
            for index, name in enumerate(header))
        placeholders = ", ".join(["?"] * len(header))

        with sqlite3.connect(self._target) as connection:
            cursor = connection.cursor()
            cursor.execute("DROP TABLE IF EXISTS {0}".format(table))
            cursor.execute("CREATE TABLE {0} ({1})".format(table, columns))
            cursor.execute("CREATE INDEX {0} ON {1} ({2})".format(
                _quote("i_{0}_id".format(self.__table_name)), table, _quote(header[0])))
            insert = "INSERT INTO {0} VALUES ({1})".format(table, placeholders)
            wrapped = progress_bar_defined(
                iterable=contents_it,
                desc="Writing output (sqlite:{0})".format(self.__table_name),
                unit="rows",
                total=total,
                file=self.__log_out)
            for row in wrapped:
                cursor.execute(insert, tuple(row))
            connection.commit()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            logger.info("Saved: {0}".format(self._target))
