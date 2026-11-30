"""Ticket 24: build the course concept catalogue and its timepoint-visible snapshots.

The catalogue says what the material covers, never who has a weakness. Every
input passes through `material_view`, which keeps the problem identity, the
course outline placement and the material titles, and drops correctness, score,
attempt counts, comments and video views. Gold labels, human rationales and
model predictions are not read at all.

Identity is course-qualified (`ch|cn|sk:course_id:local_name`), so the same
wording in two courses never merges. Snapshots obey timepoint visibility: W1
offers only what W1 evidence can relate to, and a later week may add items but
never backfills the earlier snapshot.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import json

from .assets import EVIDENCE
from .dynamic_cohort import MOOCCUBEX, parse_utc
from .dynamic_contracts import check_catalogue, validate_record
from .io import read_json, read_jsonl, write_json, write_jsonl

CATALOGUE_VERSION = "mooccubex_concept_catalogue_v1"
COHORT = Path(__file__).resolve().parents[1] / "data/mooccubex_gold100_2w_v1/inputs/cohort.jsonl"
GRANULARITY_PREFIX = {"chapter": "ch", "concept": "cn", "skill_cluster": "sk"}
OUTLINE_BASIS = "course.json outline chapter"
RELATION_BASIS = "MOOCCubeX concept-problem relation"


def material_view(row):
    """Course material only: no correctness, score, attempt count, text or video."""
    scope = row["profile_scope"]
    problems = []
    for event in row["observed_evidence"]["problem_attempt_events"]:
        metadata = event.get("problem_metadata") or {}
        if not isinstance(metadata, dict):
            raise ValueError(f"{row['window_id']}: problem_metadata must be an object")
        problems.append({
            "problem_id": event["problem_id"],
            "location": (metadata.get("location") or "").strip() or None,
            "exercise_id": (metadata.get("exercise_id") or "").strip() or None,
            "title": (metadata.get("title") or "").strip() or None,
            "has_content": bool((metadata.get("content") or "").strip()),
        })
    return {"window_id": row["window_id"], "course_id": scope["course_id"], "problems": problems}


def timepoints(cohort):
    """The planned timepoints for the cohort, each with the course and its as_of boundary."""
    rows = []
    for sequence in cohort:
        for update_index in (1, 2):
            prefix = f"w{update_index}"
            rows.append({
                "sequence_id": sequence["sequence_id"],
                "annotation_item": f"{sequence['sequence_id']}_W{update_index}",
                "update_index": update_index,
                "learner_id": sequence["learner_id"],
                "course_id": sequence["course_id"],
                "window_id": sequence[f"{prefix}_window_id"],
                "window_start": sequence[f"{prefix}_window_start"],
                "as_of_time": sequence[f"{prefix}_window_end"],
            })
    return rows


def read_material(evidence_path, points):
    """Read the frozen extraction once, keeping only the planned windows."""
    wanted = {point["window_id"]: point for point in points}
    views = {}
    with Path(evidence_path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["window_id"] not in wanted:
                continue
            view = material_view(row)
            if view["course_id"] != wanted[row["window_id"]]["course_id"]:
                raise ValueError(f"{row['window_id']}: course does not match the frozen cohort")
            views[row["window_id"]] = view
    missing = sorted(set(wanted) - set(views))
    if missing:
        raise ValueError(f"Missing extraction for planned windows: {missing[:3]}")
    return views


def load_course_outline(source, courses):
    """course.json is the authoritative outline: chapter tree, titles and exercise placement."""
    outline = {course: {"name": None, "chapters": defaultdict(lambda: {"titles": Counter(),
                                                                       "groups": Counter()}),
                        "exercise_chapter": {}} for course in courses}
    path = Path(source) / "course.json"
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            course = row.get("id")
            if course not in outline:
                continue
            entry = outline[course]
            entry["name"] = row.get("name")
            for resource in row.get("resource") or []:
                chapter = str(resource.get("chapter") or "").strip()
                if not chapter:
                    continue
                titles = [str(title).strip() for title in (resource.get("titles") or [])
                          if isinstance(title, str) and title.strip()]
                record = entry["chapters"][chapter]
                if titles:
                    record["titles"][titles[-1]] += 1
                    record["groups"][titles[0]] += 1
                resource_id = str(resource.get("resource_id") or "")
                if resource_id.startswith("Ex_"):
                    entry["exercise_chapter"][resource_id] = chapter
    absent = sorted(course for course, entry in outline.items() if not entry["chapters"])
    return outline, absent


def load_concept_relations(source, problem_ids):
    """MOOCCubeX concept-problem relations restricted to the observed problems."""
    relations = defaultdict(set)
    path = Path(source) / "concept-problem.txt"
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1] in problem_ids and parts[0].strip():
                relations[parts[1]].add(parts[0].strip())
    wanted = {concept for concepts in relations.values() for concept in concepts}
    names = {}
    if wanted:
        needles = tuple(f'"{concept}"'.encode() for concept in wanted)
        with (Path(source) / "concept.json").open("rb") as handle:
            for raw in handle:
                if not any(needle in raw for needle in needles):
                    continue
                row = json.loads(raw)
                if row.get("id") in wanted:
                    names[row["id"]] = (row.get("name") or "").strip() or row["id"]
    return relations, names


def item_id(granularity, course_id, local_name):
    return f"{GRANULARITY_PREFIX[granularity]}:{course_id}:{str(local_name).replace(':', '_')}"


def ancestors(chapter, real_chapters):
    """Real outline prefixes of a numbered chapter, nearest last. No prefix is invented."""
    parts = chapter.split(".")
    found = []
    for size in range(1, len(parts)):
        prefix = ".".join(parts[:size])
        if prefix in real_chapters:
            found.append(prefix)
    return found


EXERCISE_SUFFIXES = ("单元测试", "单元测验", "测试题", "自测题", "习题", "测验", "测试", "练习",
                     "作业", "小测")


def normalize_title(title):
    """One topic, one frozen form: drop an exercise suffix and a trailing index."""
    text = " ".join(str(title).split())
    changed = True
    while changed:
        changed = False
        trimmed = text.rstrip("0123456789 ")
        if trimmed and trimmed != text:
            text, changed = trimmed, True
        for suffix in EXERCISE_SUFFIXES:
            if text.endswith(suffix) and len(text) > len(suffix):
                text, changed = text[:-len(suffix)], True
                break
    return text or " ".join(str(title).split())


def title_groups(record):
    """Outline resource titles for one chapter, grouped by their normalized topic."""
    groups = defaultdict(Counter)
    for surface, count in record["titles"].items():
        groups[normalize_title(surface)][surface] += count
    return groups


def pick_surface(surfaces):
    return sorted(surfaces.items(), key=lambda pair: (-pair[1], len(pair[0]), pair[0]))[0][0]


def chapter_label(record, chapter):
    """The chapter's own most-used topic, or the enclosing module when it has no resource title."""
    groups = title_groups(record)
    if groups:
        topic = sorted(groups.items(),
                       key=lambda pair: (-sum(pair[1].values()), pair[0]))[0]
        return pick_surface(topic[1])
    if record["groups"]:
        return sorted(record["groups"].items(), key=lambda pair: (-pair[1], pair[0]))[0][0]
    return f"Chapter {chapter}"


def canonical_chapter(problem, entry):
    """Outline placement wins; a bare extracted location is kept only if the outline knows it."""
    outline_chapter = entry["exercise_chapter"].get(problem["exercise_id"] or "")
    location = problem["location"]
    if outline_chapter:
        return outline_chapter, "course_outline", bool(location and location != outline_chapter)
    if location and location in entry["chapters"]:
        return location, "extracted_location", False
    return None, "none", False


def slug(text, limit=60):
    cleaned = " ".join(str(text).split()).replace(":", "_")
    return cleaned[:limit] or "unnamed"


def build_course_catalogue(course_id, views, entry, relations, names):
    """Deterministic master for one course: chapters, related concepts and proposals."""
    chapter_support = defaultdict(set)
    concept_support = defaultdict(set)
    proposal_support = defaultdict(set)
    concept_chapters = defaultdict(set)
    proposals = {}
    mapping = {}
    gaps = defaultdict(set)
    for view in views:
        for problem in view["problems"]:
            identity = problem["problem_id"]
            chapter, source, disagreement = canonical_chapter(problem, entry)
            concepts = sorted(relations.get(identity, ()))
            if chapter is not None:
                chapter_support[chapter].add(identity)
                for concept in concepts:
                    concept_chapters[concept].add(chapter)
            for concept in concepts:
                concept_support[concept].add(identity)
            if disagreement:
                gaps["extracted_location_disagrees_with_outline"].add(identity)
            if source == "none" and not concepts:
                # Material the frozen outline does not cover. A label the extraction carries is
                # a proposal for review, never a canonical identity.
                label = problem["location"] or problem["title"]
                if label:
                    gaps["problem_outside_the_frozen_outline"].add(identity)
                    identifier = f"prop:{course_id}:{slug(label)}"
                    proposals[identifier] = (label, None)
                    proposal_support[identifier].add(identity)
                else:
                    gaps["problem_without_material_for_mapping"].add(identity)
            mapping[identity] = {
                "problem_id": identity,
                "course_id": course_id,
                "chapter_item_id": None if chapter is None else item_id("chapter", course_id, chapter),
                "chapter_source": source,
                "extracted_location": problem["location"],
                "outline_chapter": chapter,
                "extracted_location_disagreement": disagreement,
                "concept_item_ids": [item_id("concept", course_id, name_local(concept))
                                     for concept in concepts],
                "material_title": problem["title"],
                "has_content": problem["has_content"],
                "mappable": chapter is not None or bool(concepts),
            }
    for chapter, problems in sorted(chapter_support.items()):
        # A second distinct topic under one observed chapter is a real refinement candidate the
        # frozen catalogue does not cover; spec §5.2 keeps the chapter itself either way.
        record = entry["chapters"].get(chapter) or {"titles": Counter(), "groups": Counter()}
        label = normalize_title(chapter_label(record, chapter))
        for topic, surfaces in sorted(title_groups(record).items()):
            if topic == label:
                continue
            identifier = f"prop:{course_id}:{chapter}:{slug(topic)}"
            proposals[identifier] = (pick_surface(surfaces), chapter)
            proposal_support[identifier] |= problems
    kept_chapters = set(chapter_support)
    for chapter in sorted(chapter_support):
        kept_chapters.update(ancestors(chapter, entry["chapters"]))
    items = [chapter_record(course_id, chapter, entry, kept_chapters, entry["name"])
             for chapter in sorted(kept_chapters)]
    items += [concept_record(course_id, concept, names, concept_chapters[concept], entry["name"])
              for concept in sorted(concept_support)]
    items = drop_ambiguous_aliases(items)
    proposal_rows = [{
        "proposal_id": identifier,
        "proposed_label_text": label,
        "granularity": "concept",
        "source_chapter_ids": [] if chapter is None else [item_id("chapter", course_id, chapter)],
        "reason": ("A distinct course-material topic under this chapter that the frozen catalogue "
                   "does not identify." if chapter is not None else
                   "Observed problems reference material the frozen course outline does not cover.")
                  + " Spec §6 keeps it non-canonical until a reviewer decides whether an identity "
                    "is warranted.",
        "canonical": False,
    } for identifier, (label, chapter) in sorted(proposals.items())]
    support = {**{item_id("chapter", course_id, chapter): problems
                  for chapter, problems in chapter_support.items()},
               **{item_id("concept", course_id, name_local(concept)): problems
                  for concept, problems in concept_support.items()}}
    refinable = {item_id("chapter", course_id, chapter) for chapter in chapter_support}
    refined = {parent for concept in concept_support
               for parent in (item_id("chapter", course_id, chapter)
                              for chapter in concept_chapters[concept])}
    return {"items": items, "proposals": proposal_rows, "support": support,
            "proposal_support": dict(proposal_support), "mapping": mapping,
            "observed_chapters": sorted(chapter_support),
            "chapters_without_finer_identity": sorted(refinable - refined),
            "ancestor_only": sorted(kept_chapters - set(chapter_support)),
            "gaps": {code: sorted(ids) for code, ids in gaps.items()}}


def name_local(concept_id):
    return concept_id[2:] if concept_id.startswith("K_") else concept_id


def chapter_record(course_id, chapter, entry, kept, course_name):
    """One frozen identity per outline chapter; its other resource titles become aliases."""
    record = entry["chapters"].get(chapter) or {"titles": Counter(), "groups": Counter()}
    label = chapter_label(record, chapter)
    parents = [item_id("chapter", course_id, prefix)
               for prefix in ancestors(chapter, entry["chapters"])
               if prefix in kept]
    surfaces = set(title_groups(record).get(normalize_title(label), ())) - {label}
    return {
        "item_id": item_id("chapter", course_id, chapter),
        "granularity": "chapter",
        "label_text": label,
        "definition": f"Chapter {chapter} of {course_name or course_id} in the frozen course outline.",
        "source_chapter_ids": [],
        "parent_item_ids": parents[-1:],
        "aliases": sorted(surfaces),
        "mapping_basis": f"{OUTLINE_BASIS} {chapter}",
    }


def concept_display(concept_id, names):
    """concept.json is authoritative; where it has no entry the relation id still carries the name."""
    if concept_id in names:
        return names[concept_id], RELATION_BASIS
    body = name_local(concept_id)
    derived = body.rsplit("_", 1)[0] if "_" in body else body
    return derived, f"{RELATION_BASIS} with a name derived from the relation id (no concept.json entry)"


def concept_record(course_id, concept_id, names, chapters, course_name):
    label, basis = concept_display(concept_id, names)
    parents = sorted(item_id("chapter", course_id, chapter) for chapter in chapters)
    return {
        "item_id": item_id("concept", course_id, name_local(concept_id)),
        "granularity": "concept",
        "label_text": label,
        "definition": (f"Concept {label} related to problems of {course_name or course_id} by the "
                       "frozen MOOCCubeX concept relation."),
        "source_chapter_ids": parents,
        "parent_item_ids": parents,
        "aliases": [] if concept_id == label else [concept_id],
        "mapping_basis": f"{basis} {concept_id}",
    }


def drop_ambiguous_aliases(items):
    """One frozen identity per wording: a surface shared by two items identifies neither."""
    owners = defaultdict(set)
    for item in items:
        for alias in item["aliases"]:
            owners[alias].add(item["item_id"])
    return [{**item, "aliases": [alias for alias in item["aliases"] if len(owners[alias]) == 1]}
            for item in items]


def project_item(item, kept):
    """Restrict an item's chapter links to what this timepoint can already see."""
    projected = dict(item)
    for field in ("source_chapter_ids", "parent_item_ids"):
        if field in projected:
            projected[field] = [value for value in projected[field] if value in kept]
    return projected


def snapshot(course_id, as_of, master, visible, course_name):
    """Everything the visible evidence can relate to, and nothing a later week added."""
    kept = {identifier for identifier, problems in master["support"].items()
            if problems & visible}
    parents = {item["item_id"]: item["parent_item_ids"] for item in master["items"]}
    pending = [identifier for identifier in kept if identifier.startswith("ch:")]
    while pending:
        for parent in parents.get(pending.pop(), ()):
            if parent not in kept:
                kept.add(parent)
                pending.append(parent)
    items = [project_item(item, kept) for item in master["items"] if item["item_id"] in kept]
    proposals = [project_item(proposal, kept) for proposal in master["proposals"]
                 if master["proposal_support"].get(proposal["proposal_id"], set()) & visible]
    return {
        "schema_version": "concept_catalogue_v1",
        "catalogue_version": f"{CATALOGUE_VERSION}:{course_id}",
        "course_id": course_id,
        "as_of_time": as_of,
        "items": items,
        "proposals": proposals,
    }


def build_catalogue(cohort_path=None, evidence_path=None, source_path=None, output=None):
    cohort_path = Path(cohort_path or COHORT)
    evidence_path = Path(evidence_path or EVIDENCE)
    source_path = Path(source_path or MOOCCUBEX)
    output = Path(output)
    cohort = read_jsonl(cohort_path)
    points = timepoints(cohort)
    views = read_material(evidence_path, points)
    courses = sorted({point["course_id"] for point in points})
    outline, absent = load_course_outline(source_path, courses)
    problems = {problem["problem_id"] for view in views.values() for problem in view["problems"]}
    relations, names = load_concept_relations(source_path, problems)
    observed = defaultdict(set)
    per_course_views = defaultdict(list)
    for point in points:
        view = views[point["window_id"]]
        per_course_views[point["course_id"]].append(view)
        observed[point["course_id"]].update(problem["problem_id"] for problem in view["problems"])
    masters = {course: build_course_catalogue(course, per_course_views[course], outline[course],
                                              relations, names)
               for course in courses}
    by_sequence = {row["sequence_id"]: row for row in cohort}
    snapshots, errors = [], []
    for point in points:
        visible = set()
        for index in range(1, point["update_index"] + 1):
            window = by_sequence[point["sequence_id"]][f"w{index}_window_id"]
            visible.update(problem["problem_id"] for problem in views[window]["problems"])
        catalogue = snapshot(point["course_id"], point["as_of_time"], masters[point["course_id"]],
                             visible, outline[point["course_id"]]["name"])
        errors += [{"annotation_item": point["annotation_item"], **error}
                   for error in validate_record(catalogue, "catalogue")]
        errors += [{"annotation_item": point["annotation_item"], **error}
                   for error in check_catalogue(catalogue, point["course_id"])]
        snapshots.append({
            "sequence_id": point["sequence_id"],
            "annotation_item": point["annotation_item"],
            "update_index": point["update_index"],
            "learner_id": point["learner_id"],
            "course_id": point["course_id"],
            "window_id": point["window_id"],
            "as_of_time": point["as_of_time"],
            "visible_problem_count": len(visible),
            "catalogue": catalogue,
        })
    if errors:
        raise ValueError(f"Generated catalogue is not contract-clean: {errors[:3]}")
    masters_out = []
    for course in courses:
        latest = max(point["as_of_time"] for point in points if point["course_id"] == course)
        catalogue = snapshot(course, latest, masters[course], observed[course],
                             outline[course]["name"])
        masters_out.append({"course_id": course, "course_name": outline[course]["name"],
                            "as_of_time": latest, "observed_problem_count": len(observed[course]),
                            "catalogue": catalogue})
    mapping_rows = [row for course in courses
                    for _, row in sorted(masters[course]["mapping"].items())]
    unmapped = [row for row in mapping_rows if not row["mappable"]]
    summary = summarize(cohort, points, masters_out, snapshots, mapping_rows, unmapped, masters,
                        relations, absent,
                        {"cohort": {"path": str(cohort_path)},
                         "evidence": {"path": str(evidence_path)},
                         "mooccubex": {"path": str(source_path), "files": [
                             "course.json", "concept-problem.txt", "concept.json"]}})
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "catalogue_master.jsonl", masters_out)
    write_jsonl(output / "catalogue_snapshots.jsonl", snapshots)
    write_jsonl(output / "problem_mapping.jsonl", mapping_rows)
    write_jsonl(output / "unmapped_problems.jsonl", unmapped)
    write_json(output / "manifest.json", summary)
    return summary


def summarize(cohort, points, masters_out, snapshots, mapping_rows, unmapped, masters, relations,
              absent, sources):
    granularity = Counter(item["granularity"] for row in masters_out
                          for item in row["catalogue"]["items"])
    gaps = defaultdict(set)
    for master in masters.values():
        for code, ids in master["gaps"].items():
            gaps[code].update(ids)
    observed_chapters = sum(len(master["observed_chapters"]) for master in masters.values())
    unrefined = sum(len(master["chapters_without_finer_identity"]) for master in masters.values())
    linked = len(relations)
    return {
        "kind": "phase2_concept_catalogue_v1",
        "ticket": 24,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "catalogue_version": CATALOGUE_VERSION,
        "courses": len(masters_out),
        "sequences": len(cohort),
        "planned_timepoints": len(cohort) * 2,
        "written_snapshots": len(snapshots),
        "observed_problems": len(mapping_rows),
        "items_by_granularity": dict(granularity),
        "proposals": sum(len(row["catalogue"]["proposals"]) for row in masters_out),
        "observed_chapters": observed_chapters,
        "observed_chapters_without_a_finer_identity": unrefined,
        "problems_with_concept_relation": linked,
        "problems_mapped_to_a_chapter": sum(1 for row in mapping_rows if row["chapter_item_id"]),
        "problems_without_any_mapping": len(unmapped),
        "courses_without_outline": absent,
        "gaps_by_distinct_problem": {code: len(ids) for code, ids in sorted(gaps.items())},
        "sources": sources,
        "limitations": [
            "The catalogue describes material coverage only; it never states who has a weakness.",
            f"Frozen MOOCCubeX concept relations cover {linked} of {len(mapping_rows)} observed "
            "problems, so concept-level candidates are almost entirely absent and any refinement "
            "metric at concept granularity would have almost no catalogue to refine into.",
            "Proposals are non-canonical material titles kept for the Ticket 26 and 27 review; "
            "they are not weakness labels and are not scored.",
            "Chapter labels come from the course outline; where the frozen extraction recorded a "
            "different location, the outline wins and the disagreement is counted per problem.",
            "Problems whose extraction carries no metadata at all stay unmapped and are never "
            "merged into one shared identity.",
        ],
    }
