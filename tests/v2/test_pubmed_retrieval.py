"""Offline unit tests for Task 8 PubMed & Europe PMC retrieval (`src/v2/pubmed_retrieval.py`)."""

from __future__ import annotations

from src.v2.pubmed_retrieval import (
    PubMedClaimPool,
    PubMedEvidencePack,
    RateLimiter,
    build_claim_supplementary_queries,
    build_pair_queries,
    build_pubmed_candidate_pool,
    build_curated_fallback_pack,
    is_contaminated_article,
    merge_curated_and_pubmed_candidates,
    parse_epmc_fulltext_xml,
    parse_epmc_search_json,
    parse_ncbi_efetch_xml,
)
from src.v2.retrieval import (
    TIER_E1_PAIR,
    TIER_NONE,
    CandidateSentence,
    ClaimQueryInput,
    EvidencePack,
    RankedSentence,
    compute_evidence_sha256,
)


def test_query_builder_by_claim_type():
    pm_pair, epmc_pair = build_pair_queries("Midazolam", "Ketoconazole")
    assert pm_pair == '("Ketoconazole"[Title/Abstract] AND "Midazolam"[Title/Abstract])'
    assert epmc_pair == 'TITLE_ABS:"Ketoconazole" AND TITLE_ABS:"Midazolam"'

    # Salt-stripped fallback strips salt words cleanly.
    pm_salt, _ = build_pair_queries("Atorvastatin calcium", "Rifampin", use_salt_stripped=True)
    assert '"atorvastatin"[Title/Abstract]' in pm_salt
    assert "calcium" not in pm_salt.lower()

    # pair_interaction & not_framed MUST NOT generate single-drug supplementary queries.
    pair_item = ClaimQueryInput(
        "c1", "d1", "Ketoconazole", "Midazolam", "Ketoconazole increases Midazolam AUC",
        "Ketoconazole", "increases AUC of", "Midazolam", claim_type="pair_interaction",
    )
    nf_item = ClaimQueryInput(
        "c2", "d1", "Ketoconazole", "Midazolam", "Some vague statement",
        "Ketoconazole", "relates to", "Midazolam", claim_type="not_framed",
    )
    assert build_claim_supplementary_queries(pair_item) is None
    assert build_claim_supplementary_queries(nf_item) is None

    # metabolism_transport generates drug + enzyme/synonym query.
    mt_item = ClaimQueryInput(
        "c3", "d1", "Ketoconazole", "Midazolam", "Ketoconazole inhibits CYP3A4",
        "Ketoconazole", "inhibits", "CYP3A4", claim_type="metabolism_transport",
    )
    res_mt = build_claim_supplementary_queries(mt_item)
    assert res_mt is not None
    q_kind, pm_mt, epmc_mt = res_mt
    assert q_kind == "claim_mt"
    assert '"Ketoconazole"[Title/Abstract]' in pm_mt
    assert "CYP3A4" in pm_mt and "CYP450 3A4" in pm_mt
    assert 'TITLE_ABS:"Ketoconazole"' in epmc_mt

    # single_drug generates pharmacology / mechanism of action + salient object terms query.
    sd_item = ClaimQueryInput(
        "c4", "d1", "Ketoconazole", "Midazolam", "Ketoconazole is an azole antifungal",
        "Ketoconazole", "is an", "azole antifungal agent", claim_type="single_drug",
    )
    res_sd = build_claim_supplementary_queries(sd_item)
    assert res_sd is not None
    q_kind, pm_sd, epmc_sd = res_sd
    assert q_kind == "claim_sd"
    assert '"mechanism of action"[Title/Abstract]' in pm_sd
    assert "azole antifungal agent" in pm_sd
    assert 'TITLE_ABS:"pharmacology"' in epmc_sd


def test_ncbi_xml_and_epmc_json_parsers():
    ncbi_xml = """<?xml version="1.0"?>
    <PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation>
          <PMID>12345678</PMID>
          <Article>
            <Journal><JournalIssue><PubDate><Year>2022</Year></PubDate></JournalIssue></Journal>
            <ArticleTitle>Ketoconazole inhibition of midazolam clearance.</ArticleTitle>
            <Abstract>
              <AbstractText>Ketoconazole strongly inhibits CYP3A4 in human liver microsomes.</AbstractText>
              <AbstractText>Midazolam AUC increased 10-fold during coadministration.</AbstractText>
            </Abstract>
          </Article>
        </MedlineCitation>
        <PubmedData>
          <ArticleIdList>
            <ArticleId IdType="pmc">PMC9990001</ArticleId>
            <ArticleId IdType="doi">10.1000/test.doi</ArticleId>
          </ArticleIdList>
        </PubmedData>
      </PubmedArticle>
    </PubmedArticleSet>"""

    pm_arts = parse_ncbi_efetch_xml(ncbi_xml)
    assert len(pm_arts) == 1
    assert pm_arts[0]["pmid"] == "12345678"
    assert pm_arts[0]["pmcid"] == "PMC9990001"
    assert pm_arts[0]["doi"] == "10.1000/test.doi"
    assert pm_arts[0]["pub_year"] == "2022"
    assert "CYP3A4" in pm_arts[0]["abstract"]

    epmc_json = {
        "hitCount": 2,
        "resultList": {
            "result": [
                {
                    "pmid": "12345678",
                    "pmcid": "PMC9990001",
                    "doi": "10.1000/test.doi",
                    "title": "Duplicate PMID article",
                    "pubYear": "2022",
                    "abstractText": "Ketoconazole strongly inhibits CYP3A4 in human liver microsomes.",
                    "isOpenAccess": "Y",
                },
                {
                    "pmid": "87654321",
                    "pmcid": "PMC8880002",
                    "doi": "10.1000/epmc.2",
                    "title": "Unique EPMC clinical PK study",
                    "pubYear": "2023",
                    "abstractText": "<i>Midazolam</i> clearance was reduced significantly by ketoconazole.",
                    "isOpenAccess": "N",
                },
            ]
        },
    }
    hit_count, epmc_arts = parse_epmc_search_json(epmc_json)
    assert hit_count == 2
    assert len(epmc_arts) == 2
    assert epmc_arts[0]["is_open_access"] is True
    assert epmc_arts[1]["is_open_access"] is False
    assert "<i>" not in epmc_arts[1]["abstract"]

    # Pool deduplicates overlapping PMID 12345678 between PubMed and EPMC.
    pool = build_pubmed_candidate_pool("c1", "Ketoconazole", "Midazolam", pm_arts, epmc_arts, [])
    assert pool.pubmed_articles_fetched == 1
    assert pool.epmc_articles_fetched == 1
    assert any(c.record_id.startswith("pubmed:12345678:abstract:") for c in pool.candidates)
    assert any(c.record_id.startswith("epmc:87654321:abstract:") for c in pool.candidates)


def test_oa_fulltext_sentence_cap_and_drug_filter():
    # Build 60 sentences mentioning Ketoconazole + 10 unrelated sentences -> capped at 40, unrelated dropped.
    drug_sents = [f"Ketoconazole increased plasma concentration in observation number {i}." for i in range(60)]
    other_sents = [f"Control subjects received standard saline infusion protocol {i}." for i in range(10)]
    body_text = " ".join(other_sents + drug_sents)
    xml = f"<article><body><sec><p>{body_text}</p></sec></body></article>"

    kept = parse_epmc_fulltext_xml(xml, drug_names=["Ketoconazole hydrochloride", "Midazolam"], max_sentences=40)
    assert len(kept) == 40
    assert all("ketoconazole" in s["sentence"].lower() for s in kept)
    assert all(s["sec_idx"] == 0 and s["char_end"] > s["char_start"] for s in kept)


def test_contamination_filter_blocks_benchmark_refs():
    assert is_contaminated_article("Auditing DDI-Faithfulness in Clinical LLMs", "Some abstract.")
    assert is_contaminated_article("Graph retrieval over PrimeKG", "Evaluation of biomedical QA.")
    assert is_contaminated_article("Study of drug pairs", "We extracted pairs from DDInter 2.0.")
    assert not is_contaminated_article(
        "Pharmacokinetic interaction of ketoconazole and midazolam",
        "Ketoconazole inhibits CYP3A4 and increases oral midazolam exposure.",
    )

    pm_arts = [
        {"pmid": "1", "pmcid": "", "doi": "", "title": "DDInter benchmark audit", "pub_year": "2026",
         "abstract": "We audited PrimeKG and DDInter interaction claims."},
        {"pmid": "2", "pmcid": "", "doi": "", "title": "Clinical PK study", "pub_year": "2021",
         "abstract": "Ketoconazole markedly increases plasma concentrations of midazolam."},
    ]
    pool = build_pubmed_candidate_pool("c1", "Ketoconazole", "Midazolam", pm_arts, [], [])
    assert pool.contamination_filtered == 1
    assert pool.pubmed_articles_fetched == 1
    assert len(pool.candidates) == 1
    assert pool.candidates[0].pmid == "2"


def test_curated_merge_regimes():
    cur_cands = [
        CandidateSentence("dd:1", "Ketoconazole inhibits CYP3A4.", TIER_E1_PAIR, "interaction", "a", "b", 0, 29,
                          source_tier=TIER_E1_PAIR),
    ]
    pm_cands = [
        CandidateSentence("pubmed:1:abstract:0", "Ketoconazole inhibits CYP3A4.", "pubmed_abstract", "abstract",
                          "a", "b", 0, 29, source_tier="pubmed_abstract", pmid="1"),
        CandidateSentence("pubmed:2:abstract:0", "Midazolam AUC rose 10-fold with ketoconazole.", "pubmed_abstract",
                          "abstract", "a", "b", 0, 45, source_tier="pubmed_abstract", pmid="2"),
    ]
    merged = merge_curated_and_pubmed_candidates(cur_cands, pm_cands)
    assert len(merged) == 2
    # Exact text duplicate keeps the curated record first.
    assert merged[0].record_id == "dd:1"
    assert merged[1].record_id == "pubmed:2:abstract:0"

    # curated_fallback_pubmed keeps curated when non-empty and falls back to PubMed when curated is empty.
    cur_nonempty = EvidencePack(
        claim_id="c1", retriever_id="hybrid_rerank", config_hash="h", top_k=8, tier=TIER_E1_PAIR,
        pool_size_dedup=1, evidence_sha256=compute_evidence_sha256(["Ketoconazole inhibits CYP3A4."]),
        latency_ms=1.0,
        sentences=(RankedSentence(1, "dd:1", "Ketoconazole inhibits CYP3A4.", 1.0, 1.0, 1.0, TIER_E1_PAIR, TIER_E1_PAIR),),
    )
    pm_pack = PubMedEvidencePack(
        claim_id="c1", regime_id="pubmed_only", config_hash="h", top_k=8, pool_size_pubmed=2,
        pool_size_curated=1, n_oa_fulltext_sents=0,
        evidence_sha256=compute_evidence_sha256(["Midazolam AUC rose 10-fold with ketoconazole."]),
        latency_ms=2.0,
        sentences=(RankedSentence(1, "pubmed:2:abstract:0", "Midazolam AUC rose 10-fold with ketoconazole.",
                                  0.9, None, None, "pubmed_abstract", "pubmed_abstract", pmid="2"),),
    )
    fb_nonempty = build_curated_fallback_pack("c1", cur_nonempty, pm_pack, "h")
    assert fb_nonempty.evidence_sha256 == cur_nonempty.evidence_sha256
    assert fb_nonempty.sentences[0].record_id == "dd:1"

    cur_empty = EvidencePack(
        claim_id="c2", retriever_id="hybrid_rerank", config_hash="h", top_k=8, tier=TIER_NONE,
        pool_size_dedup=0, evidence_sha256=compute_evidence_sha256([]), latency_ms=0.1, sentences=(),
    )
    fb_empty = build_curated_fallback_pack("c2", cur_empty, pm_pack, "h")
    assert fb_empty.evidence_sha256 == pm_pack.evidence_sha256
    assert fb_empty.sentences[0].record_id == "pubmed:2:abstract:0"


def test_rate_limiter_enforces_min_interval():
    now = [100.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        now[0] += sec

    limiter = RateLimiter(max_per_second=3.0, clock=fake_clock, sleeper=fake_sleep)
    assert limiter.wait() == 0.0
    # Immediate second call must wait >= 1/3 sec.
    waited = limiter.wait()
    assert abs(waited - (1.0 / 3.0)) < 1e-9
    assert len(sleeps) == 1
    # After sufficient time elapses externally, no sleep is needed.
    now[0] += 0.5
    assert limiter.wait() == 0.0
    assert len(sleeps) == 1
