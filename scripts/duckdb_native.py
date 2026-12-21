"""native DuckDB prepared statements and exact decimal text retrieval"""

import ctypes as c
from contextlib import contextmanager
from time import perf_counter_ns

import _duckdb

lib = c.CDLL(_duckdb.__file__)
ptr = c.c_void_p
string = c.c_char_p
index = c.c_uint64


class Result(c.Structure):
    # mirror duckdb_result from duckdb.h and read cells through the C API
    _fields_ = [("counts", index * 3), ("columns", ptr), ("error", ptr), ("data", ptr)]


def bind(name, result, *args):
    func = getattr(lib, "duckdb_" + name)
    func.argtypes = args
    func.restype = result
    return func


open_db = bind("open", c.c_int, string, c.POINTER(ptr))
close_db = bind("close", None, c.POINTER(ptr))
connect = bind("connect", c.c_int, ptr, c.POINTER(ptr))
disconnect = bind("disconnect", None, c.POINTER(ptr))
query = bind("query", c.c_int, ptr, string, c.POINTER(Result))
prepare = bind("prepare", c.c_int, ptr, string, c.POINTER(ptr))
execute = bind("execute_prepared", c.c_int, ptr, c.POINTER(Result))
destroy = bind("destroy_result", None, c.POINTER(Result))
finish = bind("destroy_prepare", None, c.POINTER(ptr))
error = bind("result_error", string, c.POINTER(Result))
prepare_error = bind("prepare_error", string, ptr)
columns = bind("column_count", index, c.POINTER(Result))
rows = bind("row_count", index, c.POINTER(Result))
is_null = bind("value_is_null", c.c_bool, c.POINTER(Result), index, index)
number = bind("value_uint64", index, c.POINTER(Result), index, index)
varchar = bind("value_varchar", ptr, c.POINTER(Result), index, index)
free = bind("free", None, ptr)


def text_value(result, col, row):
    value = varchar(result, col, row)
    if not value:
        raise RuntimeError("DuckDB could not convert result to text")

    try:
        return c.string_at(value).decode()
    finally:
        free(value)


def fetch(func, *args, value=number):
    result = Result()
    try:
        if func(*args, c.byref(result)):
            raise RuntimeError(error(result))
        return read_rows(result, value)
    finally:
        destroy(result)


def read_rows(result, value):
    indices = range(columns(result))
    return [
        [None if is_null(result, j, i) else value(result, j, i) for j in indices]
        for i in range(rows(result))
    ]


class Prepared:
    def __init__(self, handle):
        self.handle = handle

    def rows(self):
        return fetch(execute, self.handle, value=text_value)

    def elapsed_ns(self):
        return self._timed(False)

    def timed_rows(self):
        return self._timed(True)

    def _timed(self, read):
        # execute_prepared materializes the result. Validation and release are untimed.
        result = Result()
        out = c.byref(result)

        try:
            start = perf_counter_ns()
            status = execute(self.handle, out)
            elapsed = perf_counter_ns() - start

            if status:
                raise RuntimeError(error(result))
            if read:
                return elapsed, read_rows(result, text_value)
            return elapsed
        finally:
            destroy(out)


class Connection:
    def __init__(self, handle):
        self.handle = handle

    @contextmanager
    def prepared(self, statement):
        plan = ptr()
        try:
            if prepare(self.handle, statement.encode(), c.byref(plan)):
                raise RuntimeError(prepare_error(plan))

            yield Prepared(plan)
        finally:
            finish(c.byref(plan))

    def sql(self, statement, *, text=False):
        return fetch(
            query, self.handle, statement.encode(), value=text_value if text else number
        )


@contextmanager
def database():
    db = ptr()
    handle = ptr()
    try:
        if open_db(None, c.byref(db)) or connect(db, c.byref(handle)):
            raise RuntimeError("Could not open in-memory DuckDB")

        yield Connection(handle)
    finally:
        if handle:
            disconnect(c.byref(handle))
        if db:
            close_db(c.byref(db))
