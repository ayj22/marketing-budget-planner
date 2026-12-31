"""Files as people really send them: read right, or refused with the row that needs repair."""
import pandas as pd
import pytest

from campaign import intake
from campaign.intake import Column, DataError

COLUMNS = (Column("shop"), Column("sales", "number", other=("revenue",)), Column("day", "date", needed=False), Column("open", "yesno", needed=False),
           Column("size", "choice", options=("small", "large"), words={"big": "large"}, needed=False), Column("visits", "whole", needed=False))


def tidy(text, unique=("shop",), **kw):
    raw = text if isinstance(text, bytes) else text.encode()
    return intake.tidy(intake.read(raw).frame, COLUMNS, unique, **kw)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-16-le", "cp1252"])
def test_any_usual_encoding_is_read(encoding):
    assert tidy("shop,sales\nCafé Zoë,5\n".encode(encoding)).frame["shop"][0] == "Café Zoë"


@pytest.mark.parametrize("sep", [",", ";", "\t", "|"])
def test_any_usual_separator_is_read(sep):
    assert tidy(f"shop{sep}sales\nA{sep}5\n").frame["sales"][0] == 5


@pytest.mark.parametrize("text, value", [("$1,200.50", 1200.5), ("(30)", None), ("40%", 0.4), ("12,5", 12.5), ("1.200,50", 1200.5), ("USD 7", 7), (" 8 ", 8), ("€9", 9)])
def test_numbers_are_read_as_people_write_them(text, value):
    raw = f'shop;sales\nA;"{text}"\n'
    if value is None:
        with pytest.raises(DataError, match="is below zero"):
            tidy(raw)
    else:
        assert tidy(raw).frame["sales"][0] == pytest.approx(value)


def test_other_names_capital_letters_and_empty_rows_are_fine():
    done = tidy(" Shop ,REVENUE,\nA,5,\n,,\nB,6,\n")
    assert done.frame["sales"].tolist() == [5, 6]


def test_personal_columns_are_left_out_and_named():
    done = tidy("shop,sales,Customer Email,Phone\nA,5,a@b.example,123\n", extras=True)
    assert list(done.frame.columns) == ["shop", "sales"] and "Customer Email and Phone" in done.remarks[0]


def test_a_file_sent_twice_counts_once_and_says_so():
    done = tidy("shop,sales\nA,5\nB,6\nA,5\nB,6\n")
    assert done.frame["sales"].sum() == 11 and "2 rows were in the file more than once" in done.remarks[0]


@pytest.mark.parametrize("text, said", [
    ("", "empty"), ("\n\n", "empty"), ("shop\nA\n", "Missing columns: sales. The file has shop"), ("shop,sales\nA,x\n", "1 value is not a number (row 2, for example “x”)"),
    ("shop,sales\nA,5\nB,\nC,\n", "2 empty cells (rows 3 and 4)"), ("shop,sales\nA,5\nA,6\n", "several rows with different values (rows 2 and 3)"), ("shop,sales\nA,-5\nB,-6\n", "2 values are below zero"),
    ("shop,sales,sales\nA,1,2\n", "more than once"), ("shop,sales\nA,5,9\n", "Row 2 has more cells"), ("shop,sales,open\nA,5,maybe\n", "not yes or no"),
    ("shop,sales,size\nA,5,huge\n", "“huge” is not known (row 2). It must be one of small, large"), ("shop,sales,visits\nA,5,1.5\n", "not a whole number"),
    ("shop,sales,day\nA,5,soon\n", "not a date"), ("shop,sales,day\nA,5,1900-01-01\n", "before the year 2000 or in the future"), ("shop,sales,day\nA,5,2150-01-01\n", "in the future"),
    (b"PK\x03\x04....", "Excel"), (b"\x00\x01\x02shop", "not a text file")])
def test_what_is_wrong_is_said_with_its_row(text, said):
    with pytest.raises(DataError) as found:
        tidy(text)
    assert said in str(found.value)


def test_values_become_what_they_mean():
    f = tidy("shop,sales,day,open,size,visits\nA,5,31/03/2026,Yes,BIG,7\nB,6,01/04/2026,n,small,8\n").frame
    assert str(f["day"][0])[:10] == "2026-03-31" and str(f["day"][1])[:10] == "2026-04-01" and f["open"].tolist() == [1, 0]
    assert f["size"].tolist() == ["large", "small"] and f["visits"].tolist() == [7, 8]


def test_a_date_that_can_be_read_two_ways_is_mentioned():
    assert any("month, then day" in r for r in tidy("shop,sales,day\nA,5,03/04/2026\n").remarks)


def test_too_few_rows_are_refused():
    with pytest.raises(DataError, match="At least 3 rows"):
        tidy("shop,sales\nA,5\n", at_least=3)
    with pytest.raises(DataError, match="At least 2 different rows"):
        tidy("shop,sales\nA,5\nA,5\n", at_least=2)


def test_downloads_never_hold_a_formula():
    text = intake.to_csv(pd.DataFrame({"=x": ["=HYPERLINK(1)", "+1", "fine"], "n": [-5, 1, 2]}))
    assert "'=HYPERLINK(1)" in text and "'+1" in text and "'=x" in text and "\nfine,2" in text and ",-5" in text
