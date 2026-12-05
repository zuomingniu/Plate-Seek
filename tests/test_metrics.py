from alpr.metrics import cer, exact_match, levenshtein, normalize_plate


def test_normalize():
    assert normalize_plate("abc-1234") == "ABC1234"
    assert normalize_plate("\u7696AY339S") == "AY339S"
    assert normalize_plate("7xyz 12_") == "7XYZ12"


def test_levenshtein_and_cer():
    assert levenshtein("ABC123", "ABC123") == 0
    assert levenshtein("ABC123", "ABD123") == 1  # substitution
    assert levenshtein("ABC123", "AB123") == 1  # deletion
    assert levenshtein("ABC123", "ABCC123") == 1  # insertion
    assert cer("ABD123", "ABC123") == 1 / 6
    assert cer("", "ABC123") == 1.0
    assert exact_match("ABC123", "ABC123")


def test_visible_pair_masked_labels():
    from alpr.metrics import visible_pair

    # UC3M-LP: two characters masked ('*'); a grey box may be read as one character ...
    assert visible_pair("2480JVX", "24*0JV*") == ("240JV", "240JV")
    assert visible_pair("2480JWX", "24*0JV*") == ("240JW", "240JV")
    # ... or as nothing
    assert visible_pair("240JV", "24*0JV*") == ("240JV", "240JV")
    assert visible_pair("191LJJ", "191*LJ*") == ("191LJ", "191LJ")
    assert visible_pair("4411WN", "441**WN") == ("441WN", "441WN")
    # genuine errors stay errors
    p, g = visible_pair("MS73X", "M5*73X*")
    assert p != g and levenshtein(p, g) == 1
    # unmasked labels are unchanged
    assert visible_pair("7abc-123", "7ABC123") == ("7ABC123", "7ABC123")
