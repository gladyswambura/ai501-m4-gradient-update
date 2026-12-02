from app.journal import Journal


def test_append_and_read(tmp_path):
    p = str(tmp_path / "j")
    j = Journal(p, fsync=True)
    j.append({"t": "a", "n": 1})
    j.close()
    j.close()                      # closing twice is safe
    assert Journal.read_all(p) == [{"t": "a", "n": 1}]


def test_torn_last_line_is_skipped(tmp_path):
    p = str(tmp_path / "j")
    j = Journal(p, fsync=False)
    j.append({"t": "a"})
    j.close()
    with open(p, "a") as f:
        f.write('{"t":"b","x":')   # crash mid-write
    assert Journal.read_all(p) == [{"t": "a"}]


def test_missing_file(tmp_path):
    assert Journal.read_all(str(tmp_path / "nope")) == []
