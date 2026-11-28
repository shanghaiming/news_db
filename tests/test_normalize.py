import datetime as dt
from news_db.store import io
from news_db.extract import normalize


def test_canonical_url():
    assert normalize.canonical_url("https://www.Example.com/a/b/?utm_source=x&fbclid=y&id=3#frag") == "https://example.com/a/b?id=3"
    assert normalize.canonical_url("http://www.bbc.co.uk/news/articles/c123?xtor=ES-211-") == "http://bbc.co.uk/news/articles/c123"


PARA = ("Oil prices rose on Tuesday after producers agreed to deepen output cuts, traders said, although gains were limited by a stronger dollar "
        "and lingering concerns about demand growth in Asia. Brent crude futures settled 2.1 percent higher at $78.40 a barrel while WTI closed at $73.85. "
        "Analysts said the market would watch inventories data due on Wednesday, with several banks revising their price forecasts upward "
        "following the announcement of the cuts, which take effect next month and run through the end of the year. " * 2)
OTHER = ("The central bank left its policy rate unchanged on Thursday but signalled that further easing remains possible if inflation cools. " * 2)


def test_simhash_near_duplicates():
    a = normalize.simhash64(PARA)
    b = normalize.simhash64(PARA + " Sources say the deal could be extended if prices remain volatile.")
    c = normalize.simhash64(OTHER)
    assert normalize.hamming(a, b) <= 3 and normalize.hamming(a, c) > 6


def test_detect_lang():
    assert normalize.detect_lang("Oil prices rose on Tuesday after producers agreed to deepen output cuts.") == "en"
    assert normalize.detect_lang("人民银行开展逆回购操作，释放长期资金约一万亿元。") == "zh"


def test_run_dedupes_and_splits_official(store):
    t = dt.datetime(2024, 1, 2, tzinfo=dt.timezone.utc)
    rows = [
        {"raw_id": "r1", "source_id": "guardian", "kind": "article", "url": "https://www.theguardian.com/a?utm_source=x", "title": "OPEC+ cuts", "text": "Oil prices rose on Tuesday after producers agreed to deepen output cuts, traders said. " * 3, "published_at": t, "retrieved_at": t, "extra": {"lead": "lead", "keywords": ["oil"]}},
        {"raw_id": "r2", "source_id": "guardian", "kind": "article", "url": "https://www.theguardian.com/a", "title": "OPEC+ cuts", "text": "Oil prices rose on Tuesday after producers agreed to deepen output cuts, traders said. " * 3, "published_at": t, "retrieved_at": t, "extra": {"lead": "lead", "keywords": []}},
        {"raw_id": "r3", "source_id": "cn-pboc", "kind": "official", "url": "https://www.pbc.gov.cn/x/1", "title": "逆回购", "text": "人民银行开展操作。" * 10, "published_at": t, "retrieved_at": t, "extra": {"agency": "PBoC", "country": "CHN", "doc_type": "statement", "release_series_id": "pboc_omo", "scheduled": False}},
    ]
    io.write_table("raw", rows)
    out = normalize.run()
    assert out == {"articles": 1, "official_docs": 1, "duplicates": 1}
    arts = io.read_table("articles")
    assert len(arts) == 2   # the repeat is written too, sharing the first row's article_id and arts[0]["article_id"] == arts[1]["article_id"]
    arts = io.read_table("articles", src=io.latest("articles", "article_id"))
    assert len(arts) == 1
    assert arts[0]["url"] == "https://theguardian.com/a" and arts[0]["lead"] == "lead" and arts[0]["lang"] == "en"
    assert arts[0]["keywords"] == '["oil"]' and arts[0]["article_id"] == normalize.io.hid("guardian", "https://theguardian.com/a")
    docs = io.read_table("official_docs")
    assert docs[0]["agency"] == "PBoC" and docs[0]["doc_type"] == "statement" and docs[0]["release_series_id"] == "pboc_omo"
    assert normalize.run() == {"articles": 0, "official_docs": 0, "duplicates": 0}
