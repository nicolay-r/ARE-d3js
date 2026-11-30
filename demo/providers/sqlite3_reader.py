from arelight.readers.sqlite import SQliteReader


class SQLite3PredictReader(SQliteReader):
    """ Read the integer labels written by `sqlite3_writer.py`. """

    def __init__(self, table_name="predict"):
        super(SQLite3PredictReader, self).__init__(table_name=table_name)
