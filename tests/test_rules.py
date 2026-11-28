import datetime as dt
from news_db.store import io
from news_db.extract import rules, taxonomy


def test_taxonomy_shapes():
    assert "energy" in taxonomy.sectors()
    assert "opec_quota" in taxonomy.sub_topics("energy")
    assert taxonomy.all_sub_topics()["opec_quota"] == "energy"
    assert taxonomy.map_coded("gdelt1", "190", None) == ("geopolitics", "conflict")
    assert taxonomy.map_coded("gdelt1", "042", None) == ("geopolitics", "diplomacy")
    assert taxonomy.map_coded("gdelt2", "190", None) == ("geopolitics", "conflict")
    assert taxonomy.map_coded("icews", None, "Fight with artillery and tanks") == ("geopolitics", "conflict")
    assert taxonomy.map_coded("icews", None, "Make statement") == ("geopolitics", "diplomacy")
    assert taxonomy.map_coded("gta", "Tariff", "US raises tariffs on steel") == ("trade_policy", "tariffs")
    assert taxonomy.map_coded("gta", "Export ban", "China bans exports of gallium") == ("trade_policy", "export_controls")
    assert taxonomy.map_coded("gta", "Mystery measure", "Something") == ("trade_policy", "quotas")
    assert taxonomy.map_coded("gsdb", None, "") == ("trade_policy", "sanctions")
    assert taxonomy.map_coded("ucdp", None, None) == ("geopolitics", "conflict")


def test_rule_score_hits_subtopics():
    lex = rules.compile_lexicon()
    s, hits = rules.score("OPEC+ agrees to deepen oil output cuts by 1.2 million barrels per day", lex)
    assert s > 0.5 and hits.get("opec_quota", 0) >= 2 and "supply_disruption" not in hits
    s2, hits2 = rules.score("人民银行宣布降准0.5个百分点，释放长期资金约1万亿元", lex)
    assert s2 > 0.3 and hits2.get("rates_decision", 0) >= 1
    s3, hits3 = rules.score("The team won the championship after a thrilling final", lex)
    assert s3 == 0.0 and hits3 == {}
    s4, hits4 = rules.score("A friend of mine voted toward the warehouse district", lex)
    assert hits4 == {}   # ascii terms match whole words only


def test_rule_score_prefix_terms():
    lex = rules.compile_lexicon()
    _, hits = rules.score("The EU imposed sanctions on Russian oil; tariffs take effect", lex)
    assert hits["sanctions"] == 1 and hits["tariffs"] == 1


def test_rules_run_scores_pending(store):
    t = dt.datetime(2024, 1, 2, tzinfo=dt.timezone.utc)
    art = {"source_id": "guardian", "url": "u", "lead": None, "keywords": None, "lang": "en", "published_at": t, "retrieved_at": t, "raw_id": "r1"}
    io.write_table("articles", [dict(art, article_id="a1", title="OPEC+ agrees to output cut", body="Oil rose."),
                                dict(art, article_id="a1", title="OPEC+ agrees to output cut", body="Oil rose."),   # repeat row, same article_id
                                dict(art, article_id="a2", title="Team wins final", body="What a match.")])
    assert rules.run() == 2
    rows = io.read_table("article_scores", src=io.latest("article_scores", "article_id"))
    assert sorted(r["stage"] for r in rows) == ["rules", "rules"] and len(rows) == 2
    a1 = next(r for r in rows if r["article_id"] == "a1")
    assert a1["rule_score"] > 0.5 and a1["relevant_score"] == a1["rule_score"] and '"opec_quota"' in a1["rule_hits"]
    assert rules.run() == 0
