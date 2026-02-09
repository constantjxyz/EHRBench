#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
from typing import List, Dict, Any, Optional, Tuple, Set
from collections import Counter, defaultdict

import polars as pl

from utils.umls.check_cui import query_umls_api_cui, query_umls_api_cui_drugbank
from utils.umls.load_umls import load_mrconso_pl, load_mrdef_pl, MRCONSO_COLS, MRDEF_COLS
from utils.semmed_db.load_data import load_semmed_relation_pl, load_semmed_sentence_pl, SEMMED_COLS, REL_SETS
from utils.common import log


class KnowledgeBase:
    """
    Polars-accelerated KnowledgeBase:
    - MRCONSO exact lookup is vectorized join
    - SemMed positive/negative checks are vectorized joins
    - MRDEF cached to dict for O(1) definition lookup
    """
    def __init__(
        self,
        umls_mrconso_path: str,
        umls_mrdef_path: str,
        umls_key: str,
        semmed_relation_path: str,
        semmed_sentence_path: str,
        semmed_neg_path: str,
        task: str,
    ):
        self.task = task
        self.umls_key = umls_key

        log("Loading knowledge bases (polars)...", level="INFO")
        t0 = time.time()

        self.df_mrconso = load_mrconso_pl(umls_mrconso_path)          # STR, CUI, SAB
        self.df_mrdef = load_mrdef_pl(umls_mrdef_path)                # CUI, DEF
        self.df_relation = load_semmed_relation_pl(semmed_relation_path)
        self.df_sentence = load_semmed_sentence_pl(semmed_sentence_path)
        self.df_neg_relation = load_semmed_relation_pl(semmed_neg_path)

        elapsed = time.time() - t0
        log(f"✓ Knowledge bases loaded in {elapsed:.1f}s", level="INFO")

        self._init_semmed_predicates()

        # CUI cache (entity -> cui)
        self.cui_cache: Dict[str, Optional[str]] = {}

        # definition cache (cui -> def) : pre-aggregate first def per CUI
        self.cui2def: Dict[str, str] = (
            self.df_mrdef
            .group_by("CUI")
            .agg(pl.first("DEF").alias("DEF"))
            .to_dict(as_series=False)
        )
        # to_dict(as_series=False) gives {"CUI":[...], "DEF":[...]}
        self.cui2def = dict(zip(self.cui2def.get("CUI", []), self.cui2def.get("DEF", [])))

        log("✓ Knowledge Base ready (polars)", level="INFO")

    # -----------------------------
    # Predicates
    # -----------------------------
    def _clean_preds(self, preds: Any) -> Set[str]:
        if not preds:
            return set()
        out = set()
        for p in preds:
            if not p:
                continue
            s = str(p).strip().upper().replace(")", "")
            if s:
                out.add(s)
        return out

    def _init_semmed_predicates(self):
        if self.task == "prescription":
            self.pos_checks = [
                ("strong", self._clean_preds(REL_SETS.get("usage", set())))
            ]
            neg_raw = REL_SETS.get("neg_usage", set())
        else:
            self.pos_checks = [
                ("strong", self._clean_preds(REL_SETS.get("cause", set()))),
                ("medium", self._clean_preds(REL_SETS.get("affect", set()))),
                ("weak", self._clean_preds(REL_SETS.get("assoc", set()))),
            ]
            neg_raw = (
                REL_SETS.get("neg_cause", set()) |
                REL_SETS.get("neg_affect", set()) |
                REL_SETS.get("neg_assoc", set())
            )
        self.neg_preds = {p for p in self._clean_preds(neg_raw) if p.startswith("NEG_")}

    # -----------------------------
    # CUI resolving (vectorized local join + API fallback)
    # -----------------------------
    def _local_lookup_terms(
        self,
        terms: List[str],
        *,
        drugbank_only: bool = False,
    ) -> Dict[str, Optional[str]]:
        if not terms:
            return {}

        df_terms = pl.DataFrame({"STR": terms})

        mr = self.df_mrconso
        if drugbank_only:
            mr = mr.filter(pl.col("SAB") == pl.lit("DRUGBANK"))

        # join & take first CUI per STR
        hit = (
            df_terms
            .join(mr, on="STR", how="left")
            .group_by("STR")
            .agg(pl.first("CUI").alias("CUI"))
        )

        d = hit.to_dict(as_series=False)
        return dict(zip(d["STR"], d["CUI"]))

    def resolve_cui_batch(self, entities: Set[str], is_drug_batch: bool = False) -> Dict[str, Optional[str]]:
        results: Dict[str, Optional[str]] = {}
        to_query = [e for e in entities if e not in self.cui_cache]

        if not to_query:
            return {e: self.cui_cache[e] for e in entities}

        log(f"Resolving {len(to_query)} new CUIs (cache: {len(self.cui_cache)} total)", level="INFO")

        # 1) local exact lookup (vectorized)
        if is_drug_batch and self.task == "prescription":
            local = self._local_lookup_terms(to_query, drugbank_only=True)
            missing = [t for t in to_query if not local.get(t)]
            if missing:
                local2 = self._local_lookup_terms(missing, drugbank_only=False)
                for k, v in local2.items():
                    if not local.get(k):
                        local[k] = v
        else:
            local = self._local_lookup_terms(to_query, drugbank_only=False)
            missing = [t for t in to_query if not local.get(t)]
            # prescription: if normal local miss, try drugbank local too (match your old fallback)
            if missing and self.task == "prescription":
                local_db = self._local_lookup_terms(missing, drugbank_only=True)
                for k, v in local_db.items():
                    if v:
                        local[k] = v
                missing = [t for t in to_query if not local.get(t)]

        # write local hits to cache
        for ent, cui in local.items():
            if cui:
                self.cui_cache[ent] = cui
                results[ent] = cui

        # 2) API fallback only for missing (still sequential)
        if missing:
            log(f"API fallback for {len(missing)} terms...", level="INFO")
            for i, ent in enumerate(missing):
                cui = None
                if is_drug_batch and self.task == "prescription":
                    cui = query_umls_api_cui_drugbank(ent, self.umls_key) or query_umls_api_cui(ent, self.umls_key)
                else:
                    cui = query_umls_api_cui(ent, self.umls_key)
                    if (not cui) and self.task == "prescription":
                        cui = query_umls_api_cui_drugbank(ent, self.umls_key)

                self.cui_cache[ent] = cui
                results[ent] = cui

                if (i + 1) % 100 == 0 or (i + 1) == len(missing):
                    log(f"  Progress(API): {i+1}/{len(missing)}", level="INFO")

        return {e: self.cui_cache.get(e) for e in entities}

    # -----------------------------
    # Definition
    # -----------------------------
    def get_definition(self, cui: str) -> Optional[str]:
        return self.cui2def.get(cui)

    def batch_positive_best(
        self,
        pairs: pl.DataFrame,  # columns: ["pair_id","cui_src","cui_tgt"]
    ) -> pl.DataFrame:
        """
        Return best positive evidence per pair_id.
        Output columns include: pair_id, strength, SUBJECT_NAME, PREDICATE, OBJECT_NAME, SENTENCE_ID
        """
        # if pairs.is_empty():
        #     return pl.DataFrame(schema={"pair_id": pl.Int64})
        if pairs.is_empty():
            return pl.DataFrame(schema={"pair_id": pl.Int64, "strength": pl.Utf8, "SUBJECT_NAME": pl.Utf8, "PREDICATE": pl.Utf8, "OBJECT_NAME": pl.Utf8, "SENTENCE_ID": pl.Utf8, "SENTENCE": pl.Utf8,})
        # join semmed
        j = pairs.join(
            self.df_relation,
            left_on=["cui_src", "cui_tgt"],
            right_on=["SUBJECT_CUI", "OBJECT_CUI"],
            how="left",
        )

        # compute strength rank
        if self.task == "prescription":
            strong = list(self.pos_checks[0][1])
            j = j.with_columns(
                pl.when(pl.col("PRED_CLEAN").is_in(strong)).then(pl.lit(3)).otherwise(pl.lit(None)).alias("rank")
            ).with_columns(
                pl.when(pl.col("rank") == 3).then(pl.lit("strong")).otherwise(pl.lit(None)).alias("strength")
            )
        else:
            strong = list(self.pos_checks[0][1])
            medium = list(self.pos_checks[1][1])
            weak = list(self.pos_checks[2][1])
            j = j.with_columns(
                pl.when(pl.col("PRED_CLEAN").is_in(strong)).then(pl.lit(3))
                .when(pl.col("PRED_CLEAN").is_in(medium)).then(pl.lit(2))
                .when(pl.col("PRED_CLEAN").is_in(weak)).then(pl.lit(1))
                .otherwise(pl.lit(None))
                .alias("rank")
            ).with_columns(
                pl.when(pl.col("rank") == 3).then(pl.lit("strong"))
                .when(pl.col("rank") == 2).then(pl.lit("medium"))
                .when(pl.col("rank") == 1).then(pl.lit("weak"))
                .otherwise(pl.lit(None))
                .alias("strength")
            )

        # keep only positive hits, then pick best (max rank) per pair_id
        j_hit = j.filter(pl.col("rank").is_not_null())
        if j_hit.is_empty():
            return pl.DataFrame(schema={"pair_id": pl.Int64})

        best = (
            j_hit
            .sort(["pair_id", "rank"], descending=[False, True])
            .group_by("pair_id")
            .first()
            .select(["pair_id", "strength", "SUBJECT_NAME", "PREDICATE", "OBJECT_NAME", "SENTENCE_ID"])
        )

        # attach sentence text if available
        if "SENTENCE_ID" in self.df_sentence.columns and "SENTENCE" in self.df_sentence.columns:
            best = best.join(self.df_sentence, on="SENTENCE_ID", how="left")

        return best

    def batch_negative_exists(
        self,
        pairs: pl.DataFrame,  # columns: ["pair_id","cui_src","cui_tgt"]
    ) -> pl.DataFrame:
        """
        Return pair_id that has negative relation (any NEG_* predicate).
        Output columns: pair_id, has_neg (bool)
        """
        if pairs.is_empty() or self.df_neg_relation.is_empty():
            return pl.DataFrame({"pair_id": [], "has_neg": []})

        neg_list = list(self.neg_preds)
        j = pairs.join(
            self.df_neg_relation,
            left_on=["cui_src", "cui_tgt"],
            right_on=["SUBJECT_CUI", "OBJECT_CUI"],
            how="left",
        )
        hit = j.filter(pl.col("PRED_CLEAN").is_in(neg_list)).select(["pair_id"]).unique()
        if hit.is_empty():
            return pl.DataFrame(schema={"pair_id": pl.Int64, "has_neg": pl.Boolean})
        return hit.with_columns(pl.lit(True).alias("has_neg"))


# -----------------------------------------------------------------------------
# Stage 2 (Polars accelerated)
# -----------------------------------------------------------------------------
def verify_relations_with_kb(
    kb: KnowledgeBase,
    samples: List[Dict[str, Any]],
    batch_size: int = 500,         # kept for signature compatibility
    verbose: bool = True,
    log_interval: int = 10,
    max_verified_per_sample: int = 3,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:

    t0 = time.time()

    # 1) collect entities
    log("Collecting entities...", level="INFO")
    all_entities: Set[str] = set()
    drug_entities: Set[str] = set()
    bg_entities: Set[str] = set()

    for sample in samples:
        for rel in sample.get("raw_relations", []):
            e1 = rel.get("entity_1")
            e2 = rel.get("entity_2")
            if e1:
                all_entities.add(e1)
                if kb.task == "prescription" and rel.get("relation") == "drug_treat":
                    drug_entities.add(e1)
            if e2:
                all_entities.add(e2)
            for bg in rel.get("entity_1_background", []):
                if bg:
                    bg_entities.add(bg)

    log(f"✓ Collected {len(all_entities)} entities ({len(drug_entities)} drugs, {len(bg_entities)} backgrounds)", level="INFO")

    # 2) resolve CUIs (vectorized local + API fallback)
    log("Batch resolving CUIs...", level="INFO")
    other_entities = all_entities - drug_entities
    entity2cui = kb.resolve_cui_batch(other_entities)
    drug2cui = kb.resolve_cui_batch(drug_entities, is_drug_batch=True)
    bg2cui = kb.resolve_cui_batch(bg_entities)
    entity2cui.update(drug2cui)

    # 3) flatten relations to a table
    rel_rows = []
    bg_pair_rows = []  # for background neg check
    pair_id = 0

    for si, sample in enumerate(samples):
        for ri, rel in enumerate(sample.get("raw_relations", [])):
            e1 = rel.get("entity_1")
            e2 = rel.get("entity_2")
            cui1 = entity2cui.get(e1)
            cui2 = entity2cui.get(e2)

            rel_rows.append({
                "pair_id": pair_id,
                "sample_idx": si,
                "rel_idx": ri,
                "entity_1": e1,
                "entity_2": e2,
                "cui1": cui1,
                "cui2": cui2,
            })

            # background pairs (bg_cui -> cui2) for neg table
            if cui2:
                for bg in rel.get("entity_1_background", []):
                    bg_cui = bg2cui.get(bg)
                    if bg_cui:
                        bg_pair_rows.append({
                            "pair_id": pair_id,
                            "cui_src": bg_cui,
                            "cui_tgt": cui2,
                        })

            pair_id += 1

    df_rel = pl.DataFrame(rel_rows)
    n_raw_relations = df_rel.height

    # drop relations missing CUIs (count as none)
    df_rel_ok = df_rel.filter(pl.col("cui1").is_not_null() & pl.col("cui2").is_not_null())

    # 4) batch positive best
    log("SemMed positive verification (batch join)...", level="INFO")
    pos_best = kb.batch_positive_best(
        df_rel_ok.select([
            pl.col("pair_id"),
            pl.col("cui1").alias("cui_src"),
            pl.col("cui2").alias("cui_tgt"),
        ])
    )
    # pos_best: pair_id -> strength + evidence fields

    # 5) batch negative exists (direct)
    log("SemMed negative verification (batch join)...", level="INFO")
    neg_direct = kb.batch_negative_exists(
        df_rel_ok.select([
            pl.col("pair_id"),
            pl.col("cui1").alias("cui_src"),
            pl.col("cui2").alias("cui_tgt"),
        ])
    )

    # neg_bg = pl.DataFrame({"pair_id": [], "has_neg": []})
    neg_bg = pl.DataFrame(schema={"pair_id": pl.Int64, "has_neg": pl.Boolean})
    if bg_pair_rows:
        df_bg_pairs = pl.DataFrame(bg_pair_rows)
        neg_bg = kb.batch_negative_exists(df_bg_pairs)

    # merge neg flags
    neg_flag = (
        pl.concat([neg_direct, neg_bg], how="vertical")
        .group_by("pair_id")
        .agg(pl.max("has_neg").alias("has_neg"))
    )

    # 6) combine: verified = has positive AND not neg
    df_verified = (
        pos_best
        .join(neg_flag, on="pair_id", how="left")
        .with_columns(pl.col("has_neg").fill_null(False))
        .filter(~pl.col("has_neg"))
    )

    # stats
    stats = Counter({"strong": 0, "medium": 0, "weak": 0, "none": 0, "neg_filtered": 0, "skipped_overflow": 0})

    # map pair_id -> (strength, evidence dict)
    verified_map: Dict[int, Dict[str, Any]] = {}
    if df_verified.height > 0:
        for r in df_verified.to_dicts():
            strength = r.get("strength")
            if strength:
                stats[strength] += 1

            evidence = {
                "source": "SemMedDB",
                "polarity": "positive",
                "strength": strength,
                "subject": r.get("SUBJECT_NAME"),
                "predicate": r.get("PREDICATE"),
                "object": r.get("OBJECT_NAME"),
                "sentence_id": r.get("SENTENCE_ID"),
            }
            if "SENTENCE" in r and r["SENTENCE"]:
                evidence["evidence_sentence"] = r["SENTENCE"]

            verified_map[int(r["pair_id"])] = {
                "strength": strength,
                "evidence": evidence,
            }

    # count none (missing CUIs or no positive)
    pos_pair_ids = set(pos_best["pair_id"].to_list()) if pos_best.height > 0 else set()
    ok_pair_ids = set(df_rel_ok["pair_id"].to_list()) if df_rel_ok.height > 0 else set()
    # missing CUIs
    stats["none"] += (n_raw_relations - len(ok_pair_ids))
    # no positive among ok pairs
    stats["none"] += (len(ok_pair_ids) - len(pos_pair_ids))

    # neg filtered count: (has positive) AND (has neg)
    if pos_best.height > 0 and neg_flag.height > 0:
        pos_df = pos_best.select("pair_id").unique()
        neg_df = neg_flag.filter(pl.col("has_neg") == True).select("pair_id").unique()
        stats["neg_filtered"] += pos_df.join(neg_df, on="pair_id", how="inner").height

    # 7) rebuild samples with early-stop per sample
    verified_samples = []
    cur_pair = 0
    for si, sample in enumerate(samples):
        if verbose and (si % log_interval == 0 or si == len(samples) - 1):
            elapsed = time.time() - t0
            rate = (si + 1) / max(elapsed, 1e-6)
            eta = (len(samples) - si - 1) / max(rate, 1e-6)
            log(f"Progress: {si+1}/{len(samples)} | Rate: {rate:.1f} samples/s | ETA: {eta:.1f}s", level="INFO")

        verified_rels = []
        raw_rels = sample.get("raw_relations", [])
        for rel in raw_rels:
            if len(verified_rels) >= max_verified_per_sample:
                stats["skipped_overflow"] += 1
                cur_pair += 1
                continue

            e1 = rel.get("entity_1")
            e2 = rel.get("entity_2")
            cui1 = entity2cui.get(e1)
            cui2 = entity2cui.get(e2)

            pack = verified_map.get(cur_pair)
            if not pack:
                cur_pair += 1
                continue

            verified_rel = {
                **rel,
                "semmed_verification": pack["evidence"],
                "entity_1_definition": kb.get_definition(cui1) if cui1 else None,
                "entity_2_definition": kb.get_definition(cui2) if cui2 else None,
            }
            verified_rels.append(verified_rel)
            cur_pair += 1

        verified_samples.append({
            **sample,
            "verified_relations": verified_rels,
            "n_verified_relations": len(verified_rels),
        })

    elapsed = time.time() - t0
    result_stats = {
        "n_samples": len(verified_samples),
        "n_raw_relations": sum(len(s.get("raw_relations", [])) for s in samples),
        "n_verified_relations": sum(len(s.get("verified_relations", [])) for s in verified_samples),
        "verification_stats": dict(stats),
        "elapsed_sec": elapsed,
        # ✅ 你要的：relation-level 通过率（0~1）
        "verification_rate": (
        (sum(len(s.get("verified_relations", [])) for s in verified_samples)) /
        max(sum(len(s.get("raw_relations", [])) for s in samples), 1)
        ),
        # ✅ 原来的其实是吞吐量，建议单独存
        "samples_per_sec": len(samples) / max(elapsed, 0.001),
    }


    log(
        f"✓ Verification complete: {result_stats['n_verified_relations']}/{result_stats['n_raw_relations']} "
        f"in {elapsed:.1f}s ({result_stats['verification_rate']:.1f} samples/s)",
        level="INFO",
    )
    log(f"  Stats: {dict(stats)}", level="INFO")
    log(f"  Skipped {stats['skipped_overflow']} relations (max={max_verified_per_sample} per sample)", level="INFO")

    return verified_samples, result_stats


# -----------------------------------------------------------------------------
# Stage 4 (Polars-assisted): build pair caches by batch join (huge speedup)
# -----------------------------------------------------------------------------
def filter_distractors_with_kb(
    kb: KnowledgeBase,
    samples: List[Dict[str, Any]],
    batch_size: int = 500,      # kept for compatibility
    verbose: bool = True,
    log_interval: int = 10,
    min_distractors: int = 3,
    max_distractors: int = 5,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:

    t0 = time.time()

    # 1) collect all entities/distractors
    log("Collecting entities and distractors...", level="INFO")
    all_entities: Set[str] = set()
    all_distractors: Set[str] = set()

    for sample in samples:
        for rel in sample.get("verified_relations", []):
            e1 = rel.get("entity_1")
            if e1:
                all_entities.add(e1)

        for qa in sample.get("base_questions", []):
            ans = qa.get("answer")
            if ans:
                all_entities.add(ans)
            for d in qa.get("distractors", []):
                dn = d.get("entity_name")
                if dn:
                    all_distractors.add(dn)

        for ev in sample.get("context_events", []):
            if ev:
                all_entities.add(ev)

    log(f"✓ Found {len(all_entities)} entities, {len(all_distractors)} distractors", level="INFO")

    # 2) resolve CUIs (cache reuse)
    log("Batch resolving CUIs (using cache)...", level="INFO")
    entity2cui = kb.resolve_cui_batch(all_entities)
    distractor2cui = kb.resolve_cui_batch(all_distractors)

    # 3) build all unique pairs we might query, then batch join once
    #    pairs needed:
    #      (cui_e1 -> cui_d), (cui_d -> cui_e1)
    #      (cui_ev -> cui_d), (cui_d -> cui_ev)
    log("Building pair cache for SemMed positive checks (batch)...", level="INFO")
    pair_set: Set[Tuple[str, str]] = set()

    # we build candidate pairs across all samples
    for sample in samples:
        # context cuis
        ctx_cuis = [entity2cui.get(ev) for ev in sample.get("context_events", []) if entity2cui.get(ev)]
        # per QA
        # answer->relation map (answer is entity_2; e1 is entity_1)
        rel_map = {}
        for rel in sample.get("verified_relations", []):
            e2 = rel.get("entity_2")
            if e2:
                rel_map[e2.lower().strip()] = rel

        for qa in sample.get("base_questions", []):
            ans = (qa.get("answer", "") or "").lower().strip()
            rel = rel_map.get(ans)
            e1 = rel.get("entity_1") if rel else None
            cui_e1 = entity2cui.get(e1) if e1 else None

            for d in qa.get("distractors", []):
                dn = d.get("entity_name")
                cui_d = distractor2cui.get(dn)
                if not cui_d:
                    continue

                if cui_e1:
                    pair_set.add((cui_e1, cui_d))
                    pair_set.add((cui_d, cui_e1))

                for cui_ev in ctx_cuis:
                    pair_set.add((cui_ev, cui_d))
                    pair_set.add((cui_d, cui_ev))

    # batch positive check: return best strength for each pair (we only need exists)
    if pair_set:
        pairs_df = pl.DataFrame(
            {
                "pair_id": list(range(len(pair_set))),
                "cui_src": [p[0] for p in pair_set],
                "cui_tgt": [p[1] for p in pair_set],
            }
        )
        pos_best = kb.batch_positive_best(pairs_df)
        pos_pairs_hit = set(zip(pos_best["pair_id"].to_list(), pos_best["strength"].to_list()))
        # faster: build a set of (src,tgt) that has ANY positive
        hit_pair_ids = set(pos_best["pair_id"].to_list()) if pos_best.height > 0 else set()
        pair_list = list(pair_set)
        pos_edge_exists: Set[Tuple[str, str]] = set(pair_list[i] for i in hit_pair_ids)
    else:
        pos_edge_exists = set()

    # 4) filter distractors (python loop, but each check is O(1) set membership)
    log(f"Filtering distractors (keep {min_distractors}-{max_distractors} per QA)...", level="INFO")
    filter_t0 = time.time()

    stats = {
        "n_qas_before": 0,
        "n_qas_after": 0,
        "n_qas_filtered_too_few": 0,
        "n_distractors_before": 0,
        "n_distractors_removed_relation": 0,
        "n_distractors_removed_overflow": 0,
        "n_distractors_removed_qa_filtered": 0,
        "n_distractors_after": 0,
        "remove_reasons": Counter(),
    }

    filtered_samples = []

    for si, sample in enumerate(samples):
        if verbose and (si % log_interval == 0 or si == len(samples) - 1):
            elapsed = time.time() - t0
            rate = (si + 1) / max(elapsed, 1e-6)
            eta = (len(samples) - si - 1) / max(rate, 1e-6)
            log(f"Progress: {si+1}/{len(samples)} | Rate: {rate:.1f} samples/s | ETA: {eta:.1f}s", level="INFO")

        # answer -> relation map
        rel_map = {}
        for rel in sample.get("verified_relations", []):
            e2 = rel.get("entity_2")
            if e2:
                rel_map[e2.lower().strip()] = rel

        ctx_cuis = [(ev, entity2cui.get(ev)) for ev in sample.get("context_events", [])]

        filtered_qas = []
        for qa in sample.get("base_questions", []):
            stats["n_qas_before"] += 1

            ans = (qa.get("answer", "") or "").lower().strip()
            rel = rel_map.get(ans)
            e1 = rel.get("entity_1") if rel else None
            cui_e1 = entity2cui.get(e1) if e1 else None

            distractors = qa.get("distractors", [])
            stats["n_distractors_before"] += len(distractors)

            kept = []
            for d in distractors:
                if len(kept) >= max_distractors:
                    stats["n_distractors_removed_overflow"] += 1
                    continue

                dn = d.get("entity_name")
                cui_d = distractor2cui.get(dn)

                if not cui_d:
                    kept.append(d)
                    continue

                remove = False
                reason = None

                # e1 <-> d
                if cui_e1:
                    if (cui_e1, cui_d) in pos_edge_exists:
                        remove = True
                        reason = "entity_1_to_distractor"
                    elif (cui_d, cui_e1) in pos_edge_exists:
                        remove = True
                        reason = "distractor_to_entity_1"

                # context <-> d
                if not remove:
                    for _, cui_ev in ctx_cuis:
                        if not cui_ev:
                            continue
                        if (cui_ev, cui_d) in pos_edge_exists:
                            remove = True
                            reason = "context_to_distractor"
                            break
                        if (cui_d, cui_ev) in pos_edge_exists:
                            remove = True
                            reason = "distractor_to_context"
                            break

                if remove:
                    stats["n_distractors_removed_relation"] += 1
                    stats["remove_reasons"][reason] += 1
                else:
                    kept.append(d)

            if len(kept) < min_distractors:
                stats["n_qas_filtered_too_few"] += 1
                stats["n_distractors_removed_qa_filtered"] += len(kept)
                continue

            qa["distractors"] = kept
            qa["n_distractors"] = len(kept)
            filtered_qas.append(qa)

            stats["n_qas_after"] += 1
            stats["n_distractors_after"] += len(kept)

        if filtered_qas:
            filtered_samples.append({**sample, "base_questions": filtered_qas})

    filter_elapsed = time.time() - filter_t0
    total_elapsed = time.time() - t0

    stats["remove_reasons"] = dict(stats["remove_reasons"])
    stats["elapsed_sec"] = total_elapsed
    stats["filtering_rate"] = len(samples) / max(filter_elapsed, 1e-6)

    log(f"✓ Filtering complete in {total_elapsed:.1f}s ({stats['filtering_rate']:.1f} samples/s)", level="INFO")
    log(f"  QAs: {stats['n_qas_after']}/{stats['n_qas_before']} kept", level="INFO")
    log(f"  QAs filtered (too few distractors): {stats['n_qas_filtered_too_few']}", level="INFO")
    log(f"  Distractors: {stats['n_distractors_after']}/{stats['n_distractors_before']} kept", level="INFO")
    log(f"    - Removed by relation: {stats['n_distractors_removed_relation']}", level="INFO")
    log(f"    - Removed by overflow (max={max_distractors}): {stats['n_distractors_removed_overflow']}", level="INFO")
    log(f"    - Removed by QA filtering: {stats['n_distractors_removed_qa_filtered']}", level="INFO")

    return filtered_samples, stats
