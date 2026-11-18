from __future__ import annotations
from collections import defaultdict
from itertools import combinations
from math import ceil
from types import SimpleNamespace
from typing import Any


DEFAULT_GRADE_SCALE = [
    {"min": 8.5, "max": 10.0, "letter": "A", "point": 4.0},
    {"min": 8.0, "max": 8.499999, "letter": "B+", "point": 3.5},
    {"min": 7.0, "max": 7.999999, "letter": "B", "point": 3.0},
    {"min": 6.5, "max": 6.999999, "letter": "C+", "point": 2.5},
    {"min": 5.5, "max": 6.499999, "letter": "C", "point": 2.0},
    {"min": 5.0, "max": 5.499999, "letter": "D+", "point": 1.5},
    {"min": 4.0, "max": 4.999999, "letter": "D", "point": 1.0},
    {"min": 0.0, "max": 3.999999, "letter": "F", "point": 0.0},
]


# Quy tắc do chủ ứng dụng xác nhận ngày 2026-09-12: khi học lại/học cải,
# kết quả mới chỉ thay kết quả cũ nếu cao hơn; nếu thấp hơn vẫn giữ kết quả cũ.
# Vì vậy phép tính chọn điểm cao nhất của từng môn và điểm F hiện tại vẫn nằm
# trong GPA cho tới khi được thay bằng một kết quả cao hơn.
USER_PROVIDED_REPEAT_RULE = "HIGHEST"
USER_PROVIDED_F_COUNTS_IN_GPA = True
USER_PROVIDED_POLICY_STATUS = "USER_PROVIDED"


def resolve_academic_policy(policy: Any | None) -> Any:
    """Apply the app owner's verified repeat policy when stored policy is absent/unverified.

    A fully verified curriculum policy remains authoritative. The fallback is
    also available for transcript-only sessions, where no StudentProfile is
    selected but repeat-grade calculations still need deterministic semantics.
    """
    if policy is not None and getattr(policy, "verification_status", None) in {
        "VERIFIED", "USER_PROVIDED", "TEST_VERIFIED",
    }:
        return policy
    return SimpleNamespace(
        repeat_rule=USER_PROVIDED_REPEAT_RULE,
        f_counts_in_gpa=USER_PROVIDED_F_COUNTS_IN_GPA,
        passing_grade_points=float(getattr(policy, "passing_grade_points", 1.0) or 1.0),
        grade_scale=getattr(policy, "grade_scale", None) or DEFAULT_GRADE_SCALE,
        verification_status=USER_PROVIDED_POLICY_STATUS,
    )


class GradeService:
    @staticmethod
    def convert(score: float, scale: list[dict[str, Any]] = DEFAULT_GRADE_SCALE) -> dict[str, Any]:
        if not 0 <= score <= 10:
            raise ValueError("Điểm hệ 10 phải nằm trong [0, 10]")
        for band in scale:
            if band["min"] <= score <= band["max"]:
                return {"letter_grade": band["letter"], "grade_point": float(band["point"])}
        raise ValueError("Điểm không khớp thang điểm; kiểm tra chính sách làm tròn")

    @staticmethod
    def validate_consistency(score: float | None, letter: str | None, point: float | None, scale=DEFAULT_GRADE_SCALE) -> list[str]:
        if score is None:
            return []
        expected = GradeService.convert(score, scale)
        warnings = []
        if letter and letter.upper() != expected["letter_grade"]:
            warnings.append(f"Điểm {score} quy đổi thành {expected['letter_grade']}, khác điểm chữ {letter}")
        if point is not None and abs(point - expected["grade_point"]) > 1e-9:
            warnings.append(f"Điểm {score} quy đổi thành {expected['grade_point']}, khác điểm hệ 4 {point}")
        return warnings

    @staticmethod
    def from_letter(letter: str, scale: list[dict[str, Any]]) -> dict[str, Any]:
        matches = [band for band in scale if str(band["letter"]).upper() == letter.strip().upper()]
        if len(matches) != 1:
            raise ValueError(f"Điểm chữ '{letter}' không ánh xạ duy nhất trong policy")
        return {"letter_grade": matches[0]["letter"], "grade_point": float(matches[0]["point"])}


class CourseStatusService:
    @staticmethod
    def _row_status(row: Any, passing_point: float) -> str:
        """Classify one transcript row without inventing missing academic facts."""
        point = getattr(row, "grade_point", None)
        letter = str(getattr(row, "letter_grade", "") or "").strip().upper()
        score = getattr(row, "score_10", None)

        point_status = None if point is None else ("PASSED" if point >= passing_point else "FAILED")
        letter_status = None
        if letter:
            if letter == "F":
                letter_status = "FAILED"
            elif letter.rstrip("+-") in {"A", "B", "C", "D"}:
                letter_status = "PASSED"
        score_status = None
        if score is not None:
            try:
                score_status = "PASSED" if GradeService.convert(score)["grade_point"] >= passing_point else "FAILED"
            except ValueError:
                return "UNKNOWN"

        explicit = {value for value in (point_status, letter_status, score_status) if value is not None}
        if len(explicit) > 1:
            return "UNKNOWN"
        if explicit:
            return explicit.pop()

        enrollment = str(getattr(row, "enrollment_status", "") or "").upper()
        if enrollment == "IN_PROGRESS":
            return "IN_PROGRESS"
        if enrollment in {"AWAITING_GRADE", "GRADED"}:
            return "AWAITING_GRADE"
        if enrollment == "NOT_TAKEN":
            return "NOT_TAKEN"
        return "UNKNOWN"

    @staticmethod
    def summarize(attempts: list[Any], passing_point: float = 1.0) -> dict[str, str]:
        by_course: dict[str, list[Any]] = defaultdict(list)
        for a in attempts:
            by_course[a.course_code.strip().upper()].append(a)
        result: dict[str, str] = {}
        for code, rows in by_course.items():
            states = [CourseStatusService._row_status(row, passing_point) for row in rows]
            if "PASSED" in states:
                result[code] = "PASSED"
            elif "IN_PROGRESS" in states:
                result[code] = "IN_PROGRESS"
            elif "AWAITING_GRADE" in states:
                result[code] = "AWAITING_GRADE"
            elif "FAILED" in states:
                result[code] = "FAILED"
            elif states and all(state == "NOT_TAKEN" for state in states):
                result[code] = "NOT_TAKEN"
            else:
                result[code] = "UNKNOWN"
        return result

    @staticmethod
    def include_curriculum_not_taken(statuses: dict[str, str], courses: list[Any]) -> dict[str, str]:
        """Add curriculum courses absent from the transcript as NOT_TAKEN."""
        result = dict(statuses)
        for course in courses:
            result.setdefault(course.code.strip().upper(), "NOT_TAKEN")
        return result


class GPAService:
    @staticmethod
    def _select(attempts: list[Any], repeat_rule: str) -> list[Any]:
        eligible = [a for a in attempts if a.enrollment_status == "GRADED" and a.grade_point is not None and a.credits]
        if repeat_rule == "ALL_ATTEMPTS":
            return eligible
        by_course: dict[str, list[Any]] = defaultdict(list)
        for attempt in eligible:
            by_course[attempt.course_code].append(attempt)
        selected = []
        for rows in by_course.values():
            if repeat_rule == "HIGHEST":
                selected.append(max(rows, key=lambda a: a.grade_point))
            elif repeat_rule == "LATEST":
                selected.append(max(rows, key=lambda a: (a.semester, a.attempt_number)))
            else:
                raise ValueError("Chính sách nhiều lần học chưa được xác định")
        return selected

    @staticmethod
    def calculate(attempts: list[Any], course_map: dict[str, Any], repeat_rule: str, f_counts: bool | None) -> dict[str, Any]:
        selected = GPAService._select(attempts, repeat_rule)
        selected_f = [a for a in selected if a.grade_point == 0 and course_map.get(a.course_code) and course_map[a.course_code].counts_toward_gpa]
        if selected_f and f_counts is None:
            return {"status": "UNKNOWN", "gpa": None, "missing_data": ["Transcript có F nhưng chưa xác minh F có tính vào GPA"]}
        points = credits = 0.0
        included = []
        for a in selected:
            course = course_map.get(a.course_code)
            if not course:
                continue
            if not course.counts_toward_gpa or (a.grade_point == 0 and not f_counts):
                continue
            points += a.credits * a.grade_point
            credits += a.credits
            included.append(a.course_code)
        if credits == 0:
            return {"status": "UNKNOWN", "gpa": None, "gpa_credits": 0, "quality_points": 0, "missing_data": ["Không có tín chỉ đủ điều kiện tính GPA"]}
        return {"status": "OK", "gpa": round(points / credits, 4), "gpa_credits": credits, "quality_points": round(points, 4), "included_courses": included}

    @staticmethod
    def plan(target: float, remaining: float, current_credits: float, current_points: float, estimated: bool = False) -> dict[str, Any]:
        current = current_points / current_credits if current_credits else None
        if remaining == 0:
            if current_credits == 0:
                return {"status": "UNKNOWN", "current_gpa": None, "target_gpa": target, "required_average": None, "max_possible_gpa": None, "feasible": None, "estimated": estimated, "reason": "Không có tín chỉ GPA hiện tại hoặc tương lai"}
            feasible = current is not None and current + 1e-9 >= target
            return {"status": "ALREADY_ACHIEVED" if feasible else "INFEASIBLE", "current_gpa": current, "target_gpa": target, "required_average": None, "max_possible_gpa": current, "feasible": feasible, "estimated": estimated}
        required = (target * (current_credits + remaining) - current_points) / remaining
        max_gpa = (current_points + remaining * 4.0) / (current_credits + remaining) if current_credits + remaining else 4.0
        if current is not None and current >= target:
            state = "ALREADY_ACHIEVED"
        elif required > 4.0 + 1e-9:
            state = "INFEASIBLE"
        else:
            state = "FEASIBLE"
        return {"status": state, "current_gpa": round(current, 4) if current is not None else None, "target_gpa": target, "required_average": round(max(0.0, required), 4), "max_possible_gpa": round(max_gpa, 4), "feasible": required <= 4.0 + 1e-9, "estimated": estimated, "assumption": "Chỉ cộng tín GPA mới, không thay điểm cũ"}


class RequirementService:
    @staticmethod
    def evaluate(groups: list[Any], statuses: dict[str, str], course_map: dict[str, Any]) -> dict[str, Any]:
        children: dict[int | None, list[Any]] = defaultdict(list)
        for g in groups:
            children[g.parent_id].append(g)
        visiting: set[int] = set()

        def one(group: Any) -> dict[str, Any]:
            if group.id in visiting:
                return {"id": group.id, "name": group.name, "status": "UNKNOWN", "warnings": ["Phát hiện vòng lặp requirement"]}
            visiting.add(group.id)
            codes = list(dict.fromkeys(group.course_codes or []))
            child_groups = children.get(group.id, [])
            config_errors = []
            if group.rule_type in {"ALL_REQUIRED", "NON_GPA_CONDITION"} and not codes and not child_groups:
                config_errors.append("Nhóm không có course hoặc child group")
            if group.rule_type == "MIN_CREDITS" and (group.required_credits is None or group.required_credits <= 0):
                config_errors.append("MIN_CREDITS cần required_credits > 0")
            if group.rule_type == "CHOOSE_N" and (group.required_count is None or group.required_count <= 0):
                config_errors.append("CHOOSE_N cần required_count > 0")
            if group.rule_type == "CHOOSE_ONE" and not codes and not child_groups:
                config_errors.append("CHOOSE_ONE không có lựa chọn")
            if group.rule_type == "ALTERNATIVE_PATH" and not child_groups:
                config_errors.append("ALTERNATIVE_PATH cần child group")
            passed = [c for c in codes if statuses.get(c) == "PASSED"]
            failed = [c for c in codes if statuses.get(c) == "FAILED"]
            unknown_credits = [c for c in codes if c not in course_map or course_map[c].credits is None]
            earned = sum(course_map[c].credits for c in passed if c in course_map and course_map[c].credits is not None)
            child_results = [one(c) for c in child_groups]
            completed_children = sum(1 for c in child_results if c.get("status") == "COMPLETED")
            child_passed = {code for child in child_results for code in child.get("passed_courses", [])}
            all_passed = set(passed) | child_passed
            direct_and_child_earned = sum(course_map[c].credits for c in all_passed if c in course_map and course_map[c].credits is not None)
            unknown = bool(config_errors) or bool(unknown_credits) or any(c.get("status") == "UNKNOWN" for c in child_results)
            rule = group.rule_type
            complete = False
            if config_errors:
                complete = False
            elif rule == "ALL_REQUIRED":
                earned = direct_and_child_earned
                complete = len(passed) == len(codes) and all(c.get("status") == "COMPLETED" for c in child_results)
            elif rule == "MIN_CREDITS":
                earned = direct_and_child_earned
                complete = earned >= group.required_credits
            elif rule in {"CHOOSE_ONE", "CHOOSE_N"}:
                needed = 1 if rule == "CHOOSE_ONE" else group.required_count
                complete = needed is not None and len(passed) + completed_children >= needed
            elif rule == "ALTERNATIVE_PATH":
                complete = completed_children >= 1
                earned = max((c.get("earned_credits", 0) for c in child_results), default=0)
            elif rule == "NON_GPA_CONDITION":
                complete = len(passed) == len(codes) and all(c.get("status") == "COMPLETED" for c in child_results)
            else:
                unknown = True
            status = "COMPLETED" if complete else ("UNKNOWN" if unknown else "INCOMPLETE")
            missing = max(0.0, (group.required_credits or 0) - earned) if group.required_credits is not None else None
            visiting.remove(group.id)
            return {"id": group.id, "name": group.name, "rule_type": rule, "required_credits": group.required_credits, "earned_credits": earned, "missing_credits": missing, "passed_courses": sorted(all_passed), "failed_courses": failed, "available_courses": [c for c in codes if statuses.get(c) not in {"PASSED", "IN_PROGRESS"}], "unknown_credit_courses": unknown_credits, "children": child_results, "status": status, "configuration_errors": config_errors, "verification_status": group.verification_status}

        roots = [one(g) for g in children.get(None, [])]
        return {"groups": roots, "overall_status": "UNKNOWN" if any(g["status"] == "UNKNOWN" for g in roots) else ("COMPLETED" if roots and all(g["status"] == "COMPLETED" for g in roots) else "INCOMPLETE")}

    @staticmethod
    def select_needed_courses(
        groups: list[Any],
        statuses: dict[str, str],
        course_map: dict[str, Any],
        recommendations: list[dict[str, Any]],
        *,
        respect_eligibility: bool = True,
        selection_priority: str = "MIN_CREDITS",
    ) -> dict[str, Any]:
        """Build a minimal valid nested requirement selection.

        Search is exhaustive for at most 20 alternatives at any decision node.
        Larger or ambiguous nodes return NEEDS_REVIEW instead of over-planning.
        Courses credited to an earlier root are reserved and cannot satisfy a
        second root; within a tree, set unions prevent parent/child duplicates.
        """
        children: dict[int | None, list[Any]] = defaultdict(list)
        for group in groups: children[group.parent_id].append(group)
        row_map = {r["code"]: r for r in recommendations}
        alternatives: dict[str, list[str]] = {}; selected: dict[str, dict[str, Any]] = {}
        contributions: dict[str, list[str]] = defaultdict(list); missing: list[str] = []; credited: set[str] = set()

        def descendants(group):
            result = list(dict.fromkeys(group.course_codes or []))
            for child in children.get(group.id, []): result.extend(descendants(child))
            return list(dict.fromkeys(result))

        def passed_codes(group, reserved):
            return {code for code in descendants(group) if statuses.get(code) == "PASSED" and code not in reserved}

        def candidate_rows(group, reserved, recursive=False):
            codes = descendants(group) if recursive else list(dict.fromkeys(group.course_codes or []))
            rows=[]
            for code in codes:
                if code in reserved or statuses.get(code) in {"PASSED", "IN_PROGRESS"}: continue
                course=course_map.get(code); row=row_map.get(code)
                if (course and course.credits is not None and row
                        and (not respect_eligibility or row.get("eligible", True))):
                    rows.append(row)
            rows.sort(key=lambda r:(-r.get("priority",0),r.get("credits",999),r["code"]))
            alternatives[group.name]=[r["code"] for r in rows]
            return rows

        def metric(codes):
            rows=[row_map[c] for c in codes if c in row_map]
            if selection_priority == "CAREER":
                # Requirement validity stays the hard constraint. Among valid
                # choices, prefer fewer courses and the greatest total score
                # from the selected career's curated elective mapping.
                return (len(codes),-sum(r.get("career_relevance",0) for r in rows),sum(r.get("credits",0) for r in rows),-sum(r.get("priority",0) for r in rows),tuple(sorted(codes)))
            return (sum(r.get("credits",0) for r in rows),len(codes),-sum(r.get("priority",0) for r in rows),tuple(sorted(codes)))

        def option(codes=None,resulting=None,reasons=None,errors=None,satisfied=True):
            return {"codes":set(codes or []),"resulting":set(resulting or []),"reasons":reasons or defaultdict(list),"errors":list(errors or []),"satisfied":satisfied}

        def merge(options, reason=None):
            out=option()
            for item in options:
                out["codes"] |= item["codes"]; out["resulting"] |= item["resulting"]
                out["errors"].extend(item["errors"]); out["satisfied"] &= item["satisfied"]
                for code,names in item["reasons"].items(): out["reasons"][code].extend(names)
            if reason:
                for code in out["codes"]:
                    if reason not in out["reasons"][code]: out["reasons"][code].append(reason)
            return out

        def direct_item(row, group_name):
            reasons=defaultdict(list); reasons[row["code"]].append(group_name)
            return option({row["code"]},{row["code"]},reasons)

        def validate(group):
            direct=group.course_codes or []; kids=children.get(group.id,[]); rule=group.rule_type
            if rule not in {"ALL_REQUIRED","MIN_CREDITS","CHOOSE_ONE","CHOOSE_N","ALTERNATIVE_PATH","NON_GPA_CONDITION"}: return "rule chưa biết"
            if rule in {"ALL_REQUIRED","NON_GPA_CONDITION"} and not direct and not kids: return "nhóm rỗng"
            if rule=="MIN_CREDITS" and (group.required_credits is None or group.required_credits<=0): return "MIN_CREDITS thiếu required_credits hợp lệ"
            if rule=="CHOOSE_N" and (group.required_count is None or group.required_count<=0): return "CHOOSE_N thiếu required_count hợp lệ"
            if rule=="CHOOSE_ONE" and not direct and not kids: return "CHOOSE_ONE không có lựa chọn"
            if rule=="ALTERNATIVE_PATH" and not kids: return "ALTERNATIVE_PATH không có child"
            return None

        def choose_combinations(items, predicate, limit_message):
            if len(items)>20: return None,[limit_message]
            valid=[]
            for count in range(len(items)+1):
                for combo in combinations(items,count):
                    merged=merge(combo)
                    if merged["satisfied"] and predicate(combo,merged): valid.append(merged)
            return (min(valid,key=lambda x:metric(x["codes"])) if valid else None),[]

        def solve(group, reserved):
            invalid=validate(group)
            if invalid: return option(errors=[f"{group.name}: {invalid}"],satisfied=False)
            rule=group.rule_type; kids=children.get(group.id,[]); existing=passed_codes(group,reserved)
            if rule in {"ALL_REQUIRED","NON_GPA_CONDITION"}:
                parts=[]; direct=candidate_rows(group,reserved)
                unresolved=[c for c in group.course_codes or [] if c not in reserved and statuses.get(c) not in {"PASSED","IN_PROGRESS"} and c not in {r["code"] for r in direct}]
                parts.extend(direct_item(r,group.name) for r in direct)
                parts.extend(solve(child,reserved | set(group.course_codes or [])) for child in kids)
                out=merge(parts,group.name); out["resulting"] |= existing
                if unresolved:
                    out["errors"].append(
                        f"{group.name}: chưa thể xếp ngay {', '.join(unresolved)}"
                    )
                    out["satisfied"] = False
                return out
            if rule=="MIN_CREDITS":
                known_existing={c for c in existing if c in course_map and course_map[c].credits is not None}
                earned=sum(course_map[c].credits for c in known_existing)
                if earned+1e-9>=group.required_credits: return option(resulting=known_existing)
                rows=candidate_rows(group,reserved,recursive=True)
                items=[direct_item(r,group.name) for r in rows]
                chosen,errors=choose_combinations(items,lambda combo,merged: earned+sum(course_map[c].credits for c in merged["codes"] if c in course_map)>=group.required_credits,f"{group.name}: quá 20 lựa chọn để tối ưu an toàn")
                if chosen is None: return option(resulting=known_existing,errors=errors or [f"{group.name}: không đủ tín chỉ đã biết"],satisfied=False)
                chosen["resulting"] |= known_existing; return chosen
            if rule in {"CHOOSE_ONE","CHOOSE_N"}:
                required=1 if rule=="CHOOSE_ONE" else group.required_count
                direct_passed=[c for c in group.course_codes or [] if c in existing]
                completed_children=[]; child_options=[]
                for child in kids:
                    child_solution=solve(child,reserved)
                    if child_solution["satisfied"] and not child_solution["codes"]: completed_children.append(child_solution)
                    elif child_solution["satisfied"]: child_options.append(child_solution)
                already=len(direct_passed)+len(completed_children); need=max(0,required-already)
                if need==0: return merge(completed_children)
                direct_options=[direct_item(r,group.name) for r in candidate_rows(group,reserved)]
                items=direct_options+child_options
                chosen,errors=choose_combinations(items,lambda combo,merged: len(combo)==need,f"{group.name}: quá 20 lựa chọn để tối ưu an toàn")
                if chosen is None: return option(errors=errors or [f"{group.name}: không đủ direct course/child group hợp lệ"],satisfied=False)
                return merge([*completed_children,chosen],group.name)
            # ALTERNATIVE_PATH: solve each child and pick one complete minimal path.
            choices=[(child,solve(child,reserved)) for child in kids]
            valid=[(child,choice) for child,choice in choices if choice["satisfied"]]
            if not valid:
                _, partial = min(choices, key=lambda pair: (
                    pair[0].verification_status != "VERIFIED",
                    len(pair[1]["errors"]), metric(pair[1]["codes"]),
                ))
                partial["errors"] = [f"{group.name}: chưa hoàn tất được một lộ trình"] + partial["errors"]
                partial["satisfied"] = False
                return partial
            _, chosen = min(valid, key=lambda pair: (
                pair[0].verification_status != "VERIFIED", metric(pair[1]["codes"]),
            ))
            return merge([chosen],group.name)

        for root in children.get(None,[]):
            solved=solve(root,credited)
            missing.extend(solved["errors"])
            for code in solved["codes"]:
                if code in selected: continue
                selected[code]={**row_map[code]}; contributions[code].extend(solved["reasons"].get(code,[root.name]))
            if not solved["satisfied"]: continue
            credited |= solved["resulting"] | solved["codes"]
        for code,row in selected.items(): row["requirement_contributions"]=list(dict.fromkeys(contributions[code]))
        unmapped_failed=[code for code,state in statuses.items() if state=="FAILED" and not any(code in descendants(g) for g in children.get(None,[]))]
        if unmapped_failed: missing.append("Môn F chưa nằm trong requirement đã biết: "+", ".join(sorted(unmapped_failed)))
        return {"selected_courses": list(selected.values()),"alternatives":alternatives,"missing_data":list(dict.fromkeys(missing)),"status":"NEEDS_REVIEW" if missing else "OK"}


class RetakeService:
    @staticmethod
    def recommend(candidates: list[Any], strategy: str, max_credits: float | None, required_gain: float | None) -> dict[str, Any]:
        rows = []
        for c in candidates:
            gain = c.credits * max(0.0, c.expected_grade_point - c.old_grade_point)
            rows.append({**c.model_dump(), "quality_point_gain": round(gain, 4)})
        mandatory = [r for r in rows if r["mandatory"]]
        optional = [r for r in rows if not r["mandatory"] and r["quality_point_gain"] > 0]
        mandatory_credits = sum(r["credits"] for r in mandatory)
        if max_credits is not None and mandatory_credits > max_credits + 1e-9:
            return {"strategy": strategy, "selected": [], "total_credits": 0, "quality_point_gain": 0, "feasible": False,
                    "reason": f"Các môn bắt buộc cần {mandatory_credits:g} tín, vượt giới hạn {max_credits:g} tín",
                    "blocked_mandatory": mandatory, "optimal_within_candidates": True,
                    "assumptions": ["Giới hạn tín học lại/cải là ràng buộc cứng", "Điểm mới là giả định kịch bản"]}

        # Exact dynamic program. For equal (course count, credit load), only the
        # greatest gain can ever improve any supported objective. This avoids
        # the old 20-candidate ceiling without enumerating every subset.
        mandatory_gain = sum(r["quality_point_gain"] for r in mandatory)
        states: dict[tuple[int, float], tuple[float, list[dict[str, Any]]]] = {
            (0, 0.0): (0.0, [])
        }
        for row in optional:
            updated = dict(states)
            for (count, credits), (gain, chosen) in states.items():
                next_credits = round(credits + row["credits"], 6)
                if (max_credits is not None
                        and mandatory_credits + next_credits > max_credits + 1e-9):
                    continue
                key = (count + 1, next_credits)
                candidate = (gain + row["quality_point_gain"], chosen + [row])
                previous = updated.get(key)
                if (previous is None or candidate[0] > previous[0] + 1e-9 or (
                        abs(candidate[0] - previous[0]) <= 1e-9
                        and tuple(item["course_code"] for item in candidate[1])
                        < tuple(item["course_code"] for item in previous[1]))):
                    updated[key] = candidate
            states = updated
        feasible_selections = [
            (mandatory + chosen, mandatory_credits + credits, mandatory_gain + gain)
            for (_, credits), (gain, chosen) in states.items()
        ]

        if required_gain is not None:
            eligible = [x for x in feasible_selections if x[2] + 1e-9 >= required_gain]
            if not eligible:
                max_gain = max((x[2] for x in feasible_selections), default=0)
                return {"strategy": strategy, "selected": mandatory, "total_credits": mandatory_credits,
                        "quality_point_gain": round(sum(r["quality_point_gain"] for r in mandatory), 4), "feasible": False,
                        "reason": f"Mức tăng tối đa trong giới hạn là {max_gain:g}, thấp hơn yêu cầu {required_gain:g}",
                        "optimal_within_candidates": True,
                        "assumptions": ["Mức tăng áp dụng cho chính sách thay thế điểm tương ứng", "Điểm mới là giả định kịch bản"]}
        else:
            eligible = feasible_selections

        if strategy == "MIN_RETAKE_COURSES":
            # Without a requested gain, mandatory courses alone satisfy the objective.
            key = lambda x: (len(x[0]), x[1], -x[2], tuple(r["course_code"] for r in x[0]))
        elif strategy == "MIN_RETAKE_CREDITS":
            key = lambda x: (x[1], len(x[0]), -x[2], tuple(r["course_code"] for r in x[0]))
        elif strategy == "MAX_GPA_GAIN_WITHIN_LIMIT":
            key = lambda x: (-x[2], x[1], len(x[0]), tuple(r["course_code"] for r in x[0]))
        else:  # BALANCED: gain first, then efficiency and a stable tie-break.
            key = lambda x: (-x[2], x[1], len(x[0]), tuple(r["course_code"] for r in x[0]))
        selected, total_credits, gain = min(eligible, key=key)
        return {"strategy": strategy, "selected": selected, "total_credits": total_credits,
                "quality_point_gain": round(gain, 4), "feasible": True, "reason": None,
                "optimal_within_candidates": True,
                "assumptions": ["Mức tăng áp dụng cho chính sách thay thế điểm tương ứng", "Điểm mới là giả định kịch bản", "Tối ưu chính xác trong tập candidate đầu vào"]}


class StudyPlanService:
    @staticmethod
    def build(courses: list[dict[str, Any]], max_credits: float, semesters: int | None,
              mode: str, completed_courses: set[str] | None = None) -> dict[str, Any]:
        supported = {"FASTEST_GRADUATION", "GPA_FOCUSED", "CAREER_FOCUSED", "BALANCED"}
        if mode not in supported:
            return {"status": "UNSUPPORTED", "reason": f"Planning mode không hỗ trợ: {mode}", "semesters": [], "unassigned": [], "unknown_credit_courses": [], "search_exact": False}
        known = [c for c in courses if c.get("credits") is not None and c.get("eligible", True)]
        unknown = [c["code"] for c in courses if c.get("credits") is None]
        search_exact = len(known) <= 32
        oversized = [c["code"] for c in known if c["credits"] > max_credits + 1e-9]
        if oversized:
            return {"status": "INFEASIBLE", "reason": "Có môn vượt giới hạn tín chỉ một kỳ", "semesters": [], "unassigned": oversized, "unknown_credit_courses": unknown, "search_exact": True}
        if mode == "CAREER_FOCUSED":
            sort_key = lambda c: (-c.get("career_relevance", 0), -c.get("priority", 0), -c["credits"], c["code"])
        elif mode == "GPA_FOCUSED":
            sort_key = lambda c: (-(c.get("expected_grade_point") or 0), -c.get("priority", 0), -c["credits"], c["code"])
        elif mode == "FASTEST_GRADUATION":
            sort_key = lambda c: (-c["credits"], -c.get("priority", 0), c["code"])
        else:
            sort_key = lambda c: (-c.get("priority", 0), -c["credits"], c["code"])
        known.sort(key=sort_key)
        enforce_prerequisites = completed_courses is not None
        completed_courses = set(completed_courses or set())
        selected_codes = {row["code"] for row in known}
        missing_external = sorted({
            prerequisite
            for row in known for prerequisite in (row.get("prerequisites") or [])
            if prerequisite not in completed_courses and prerequisite not in selected_codes
        }) if enforce_prerequisites else []
        if missing_external:
            return {"status": "INFEASIBLE", "reason": "Thiếu môn tiên quyết trong kế hoạch: " + ", ".join(missing_external),
                    "semesters": [], "unassigned": [c["code"] for c in known],
                    "unknown_credit_courses": unknown, "search_exact": True}
        if enforce_prerequisites:
            ordered=[]; pending=list(known); available=set(completed_courses)
            while pending:
                ready=[row for row in pending if all(
                    prerequisite in available for prerequisite in (row.get("prerequisites") or [])
                )]
                if not ready:
                    return {"status": "INFEASIBLE", "reason": "Chuỗi môn tiên quyết có vòng lặp hoặc không thể hoàn thành",
                            "semesters": [], "unassigned": [c["code"] for c in pending],
                            "unknown_credit_courses": unknown, "search_exact": True}
                ready.sort(key=sort_key)
                row=ready[0]; pending.remove(row); ordered.append(row); available.add(row["code"])
            known=ordered
        minimum = max(1, ceil(sum(c["credits"] for c in known) / max_credits)) if known else 0
        if semesters is not None and minimum > semesters:
            return {"status": "INFEASIBLE", "reason": f"Tổng tín chỉ cần ít nhất {minimum} kỳ", "semesters": [], "unassigned": [c["code"] for c in known], "unknown_credit_courses": unknown, "search_exact": True}

        def pack(horizon: int):
            loads = [0.0] * horizon
            bins: list[list[dict[str, Any]]] = [[] for _ in range(horizon)]
            assigned: dict[str, int] = {}
            if not search_exact:
                for course in known:
                    earliest = 0
                    if enforce_prerequisites:
                        selected_prerequisites = [p for p in (course.get("prerequisites") or []) if p in assigned]
                        if selected_prerequisites:
                            earliest = max(assigned[p] for p in selected_prerequisites) + 1
                    choices = [i for i in range(earliest, horizon)
                               if loads[i] + course["credits"] <= max_credits + 1e-9]
                    if not choices:
                        return None
                    chosen = min(choices, key=lambda i: (loads[i], i))
                    loads[chosen] += course["credits"]
                    bins[chosen].append(course)
                    assigned[course["code"]] = chosen
                return bins, loads
            # Complete backtracking with symmetry pruning for bounded plans.
            def place(index: int) -> bool:
                if index == len(known): return True
                course = known[index]
                tried_loads = set()
                order = sorted(range(horizon), key=lambda i: (loads[i], i)) if mode == "BALANCED" else range(horizon)
                for i in order:
                    marker = round(loads[i], 8)
                    if marker in tried_loads: continue
                    tried_loads.add(marker)
                    prerequisites = course.get("prerequisites") or []
                    prerequisites_ready = (not enforce_prerequisites or all(
                        prerequisite in completed_courses
                        or (prerequisite in assigned and assigned[prerequisite] < i)
                        for prerequisite in prerequisites
                    ))
                    if prerequisites_ready and loads[i] + course["credits"] <= max_credits + 1e-9:
                        loads[i] += course["credits"]; bins[i].append(course); assigned[course["code"]] = i
                        if place(index + 1): return True
                        assigned.pop(course["code"], None); bins[i].pop(); loads[i] -= course["credits"]
                return False
            return (bins, loads) if place(0) else None

        if semesters is None:
            packed = None; horizon = minimum
            while horizon <= max(1, len(known)) and packed is None:
                packed = pack(horizon)
                if packed is None: horizon += 1
        else:
            horizon = semesters; packed = pack(horizon)
        if packed is None:
            status = "INFEASIBLE" if search_exact else "NEEDS_REVIEW"
            return {"status": status, "reason": f"Chưa xếp được trong {horizon} kỳ với giới hạn {max_credits:g} tín", "semesters": [], "unassigned": [c["code"] for c in known], "unknown_credit_courses": unknown, "search_exact": search_exact}
        bins, loads = packed
        buckets = [{"semester": i + 1, "credits": round(loads[i], 4), "courses": bins[i]} for i in range(horizon)]
        return {"status": "OK", "mode": mode, "objective": {"FASTEST_GRADUATION": "Số kỳ ít nhất", "BALANCED": "Ưu tiên và cân bằng tải", "CAREER_FOCUSED": "Liên quan nghề trước", "GPA_FOCUSED": "Điểm dự kiến cao trước"}[mode], "semesters": buckets, "unassigned": [], "unknown_credit_courses": unknown, "search_exact": search_exact, "warnings": ["Kế hoạch dự kiến vì chưa có lịch mở lớp"] + ([] if search_exact else ["Kế hoạch dùng cách xếp tham lam vì có hơn 32 môn cần xếp"])}
