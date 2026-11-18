from types import SimpleNamespace as NS
import pytest
from app.services.academic import CourseStatusService, GPAService, GradeService, RequirementService, RetakeService, StudyPlanService


def attempt(code, point, credits=3, status="GRADED", semester="1", number=1):
    return NS(course_code=code, grade_point=point, credits=credits, enrollment_status=status, semester=semester, attempt_number=number)


@pytest.mark.parametrize("score,letter,point", [(8.5,"A",4),(8.0,"B+",3.5),(7.0,"B",3),(6.5,"C+",2.5),(5.5,"C",2),(5.0,"D+",1.5),(4.0,"D",1),(3.99,"F",0)])
def test_grade_boundaries(score, letter, point):
    assert GradeService.convert(score) == {"letter_grade":letter,"grade_point":point}


@pytest.mark.parametrize("score", [-.1,10.1])
def test_grade_rejects_invalid(score):
    with pytest.raises(ValueError): GradeService.convert(score)


def test_grade_conflict_is_preserved_as_warning():
    warnings = GradeService.validate_consistency(7.8, "B+", 3.5)
    assert warnings and "khác" in warnings[0]


def test_status_failed_then_passed_is_passed():
    rows = [attempt("X", 0, semester="1"), attempt("X", 2, semester="2", number=2)]
    assert CourseStatusService.summarize(rows)["X"] == "PASSED"


def test_status_distinguishes_in_progress_and_awaiting():
    assert CourseStatusService.summarize([attempt("X", None, status="IN_PROGRESS")])["X"] == "IN_PROGRESS"
    assert CourseStatusService.summarize([attempt("Y", None, status="AWAITING_GRADE")])["Y"] == "AWAITING_GRADE"


def test_status_distinguishes_not_taken_and_graded_without_result():
    assert CourseStatusService.summarize([attempt("X", None, status="NOT_TAKEN")])["X"] == "NOT_TAKEN"
    assert CourseStatusService.summarize([attempt("Y", None, status="GRADED")])["Y"] == "AWAITING_GRADE"
    statuses = CourseStatusService.include_curriculum_not_taken(
        {"X": "PASSED"}, [NS(code="X"), NS(code="Z")])
    assert statuses == {"X": "PASSED", "Z": "NOT_TAKEN"}


def test_weighted_gpa_and_non_gpa_course():
    rows = [attempt("A",4,3),attempt("B",2,2),attempt("P",4,1)]
    courses = {"A":NS(counts_toward_gpa=True),"B":NS(counts_toward_gpa=True),"P":NS(counts_toward_gpa=False)}
    result = GPAService.calculate(rows,courses,"LATEST",True)
    assert result["gpa"] == 3.2 and result["gpa_credits"] == 5


def test_repeat_policies_are_distinct():
    rows=[attempt("A",1,semester="1"),attempt("A",3,semester="2",number=2),attempt("A",4,semester="0",number=3)]
    course={"A":NS(counts_toward_gpa=True)}
    assert GPAService.calculate(rows,course,"LATEST",True)["gpa"] == 3
    assert GPAService.calculate(rows,course,"HIGHEST",True)["gpa"] == 4
    assert GPAService.calculate(rows,course,"ALL_ATTEMPTS",True)["gpa"] == pytest.approx(8/3,abs=1e-4)


def test_unknown_f_policy_blocks_official_gpa():
    result=GPAService.calculate([attempt("A",0)],{"A":NS(counts_toward_gpa=True)},"LATEST",None)
    assert result["status"] == "UNKNOWN"


def test_unknown_f_policy_not_needed_when_selected_attempts_have_no_f():
    result=GPAService.calculate([attempt("A",3)],{"A":NS(counts_toward_gpa=True)},"LATEST",None)
    assert result["status"] == "OK" and result["gpa"] == 3


def test_gpa_plan_dynamic_targets_and_infeasible():
    feasible=GPAService.plan(2.83,30,75,2.6*75,True)
    impossible=GPAService.plan(3.9,10,100,2.0*100)
    assert feasible["target_gpa"] == 2.83 and feasible["required_average"] != 3.2
    assert impossible["status"] == "INFEASIBLE"


def test_gpa_plan_no_remaining_credits():
    assert GPAService.plan(3.0,0,30,90)["status"] == "ALREADY_ACHIEVED"
    assert GPAService.plan(3.1,0,30,90)["status"] == "INFEASIBLE"
    assert GPAService.plan(0,0,0,0)["status"] == "UNKNOWN"


def group(id, rule, courses, credits=None, count=None, parent=None):
    return NS(id=id,parent_id=parent,name=f"G{id}",rule_type=rule,course_codes=courses,required_credits=credits,required_count=count,verification_status="TEST")


def test_requirement_min_credits_and_unknown_credit():
    result=RequirementService.evaluate([group(1,"MIN_CREDITS",["A","B"],3)],{"A":"PASSED"},{"A":NS(credits=3),"B":NS(credits=None)})
    assert result["groups"][0]["status"] == "COMPLETED"
    result2=RequirementService.evaluate([group(1,"MIN_CREDITS",["A","B"],6)],{"A":"PASSED"},{"A":NS(credits=3),"B":NS(credits=None)})
    assert result2["groups"][0]["status"] == "UNKNOWN"


def test_requirement_choose_and_nested_alternative():
    groups=[group(1,"ALTERNATIVE_PATH",[]),group(2,"ALL_REQUIRED",["A"],parent=1),group(3,"ALL_REQUIRED",["B"],parent=1)]
    result=RequirementService.evaluate(groups,{"A":"PASSED"},{"A":NS(credits=3),"B":NS(credits=3)})
    assert result["groups"][0]["status"] == "COMPLETED"
    choose=RequirementService.evaluate([group(4,"CHOOSE_N",["A","B","C"],count=2)],{"A":"PASSED","C":"PASSED"},{c:NS(credits=3) for c in "ABC"})
    assert choose["overall_status"] == "COMPLETED"


@pytest.mark.parametrize("invalid",[
    group(10,"ALL_REQUIRED",[]),
    group(11,"MIN_CREDITS",["A"],credits=None),
    group(12,"CHOOSE_N",["A"],count=0),
    group(13,"NON_GPA_CONDITION",[]),
    group(14,"CHOOSE_ONE",[]),
    group(15,"ALTERNATIVE_PATH",[]),
])
def test_invalid_requirement_config_never_completes_vacuously(invalid):
    result=RequirementService.evaluate([invalid],{},{} )["groups"][0]
    assert result["status"] == "UNKNOWN" and result["configuration_errors"]


def test_nested_parent_rolls_up_child_courses_without_vacuous_completion():
    groups=[group(20,"ALL_REQUIRED",[]),group(21,"ALL_REQUIRED",["A"],parent=20)]
    complete=RequirementService.evaluate(groups,{"A":"PASSED"},{"A":NS(credits=3)})["groups"][0]
    incomplete=RequirementService.evaluate(groups,{}, {"A":NS(credits=3)})["groups"][0]
    assert complete["status"] == "COMPLETED" and complete["passed_courses"] == ["A"]
    assert incomplete["status"] == "INCOMPLETE"


def test_requirement_selector_picks_only_needed_electives_and_keeps_alternatives():
    groups=[group(30,"MIN_CREDITS",["A","B","C"],credits=3)]
    courses={c:NS(credits=3) for c in "ABC"}
    recommendations=[{"code":c,"credits":3,"priority":3 if c=="B" else 1,"eligible":True} for c in "ABC"]
    selected=RequirementService.select_needed_courses(groups,{},courses,recommendations)
    assert [r["code"] for r in selected["selected_courses"]] == ["B"]
    assert selected["alternatives"]["G30"] == ["B","A","C"]


def test_career_selection_prefers_curated_mapping_score_after_requirement_is_valid():
    groups=[group(31,"MIN_CREDITS",["A","B"],credits=3)]
    courses={c:NS(credits=3) for c in "AB"}
    recommendations=[
        {"code":"A","credits":3,"priority":10,"career_relevance":0,"eligible":True},
        {"code":"B","credits":3,"priority":1,"career_relevance":1,"eligible":True},
    ]
    selected=RequirementService.select_needed_courses(
        groups,{},courses,recommendations,selection_priority="CAREER")
    assert [row["code"] for row in selected["selected_courses"]] == ["B"]


def test_nested_alternative_path_selects_only_minimum_child_courses():
    groups=[group(40,"ALTERNATIVE_PATH",[]),group(41,"MIN_CREDITS",["A","B","C"],credits=3,parent=40)]
    courses={c:NS(credits=3) for c in "ABC"}
    recommendations=[{"code":c,"credits":3,"priority":{"A":1,"B":5,"C":2}[c],"eligible":True} for c in "ABC"]
    result=RequirementService.select_needed_courses(groups,{},courses,recommendations)
    assert result["status"] == "OK"
    assert [r["code"] for r in result["selected_courses"]] == ["B"]


def test_choose_one_parent_treats_valid_child_plan_as_one_option():
    groups=[group(50,"CHOOSE_ONE",["X"]),group(51,"MIN_CREDITS",["A","B","C"],credits=3,parent=50)]
    courses={c:NS(credits=3) for c in "XABC"}
    recommendations=[{"code":c,"credits":3,"priority":{"X":1,"A":2,"B":7,"C":3}[c],"eligible":True} for c in "XABC"]
    result=RequirementService.select_needed_courses(groups,{},courses,recommendations)
    assert [r["code"] for r in result["selected_courses"]] == ["B"]


def test_selector_does_not_credit_overlapping_course_to_two_roots():
    groups=[group(60,"MIN_CREDITS",["A","B"],credits=3),group(61,"MIN_CREDITS",["A","C"],credits=3)]
    courses={c:NS(credits=3) for c in "ABC"}
    recommendations=[{"code":c,"credits":3,"priority":{"A":9,"B":2,"C":1}[c],"eligible":True} for c in "ABC"]
    result=RequirementService.select_needed_courses(groups,{},courses,recommendations)
    codes=[r["code"] for r in result["selected_courses"]]
    assert codes == ["A","C"]
    assert len(codes) == len(set(codes))


class Candidate:
    def __init__(self,code,credits,old,new,mandatory=False): self.course_code=code;self.credits=credits;self.old_grade_point=old;self.expected_grade_point=new;self.mandatory=mandatory
    def model_dump(self): return vars(self)


def test_retake_exact_minimum_course_search():
    candidates=[Candidate("A",3,1,4),Candidate("B",2,1,4),Candidate("C",3,2,4)]
    result=RetakeService.recommend(candidates,"MIN_RETAKE_COURSES",None,8)
    assert result["feasible"] and len(result["selected"]) == 1 and result["selected"][0]["course_code"] == "A"


def test_retake_mandatory_courses_respect_hard_credit_cap():
    result=RetakeService.recommend([Candidate("F1",4,0,2,True),Candidate("F2",3,0,2,True)],"BALANCED",6,None)
    assert result["feasible"] is False
    assert result["selected"] == []
    assert "vượt giới hạn" in result["reason"]


def test_retake_cap_applies_even_when_mandatory_gain_reaches_target():
    result=RetakeService.recommend([Candidate("F1",7,0,4,True)],"MIN_RETAKE_COURSES",6,10)
    assert result["feasible"] is False and result["quality_point_gain"] == 0


def test_retake_strategies_have_defined_objectives():
    rows=[Candidate("A",3,1,4),Candidate("B",2,1,4)]
    assert RetakeService.recommend(rows,"MIN_RETAKE_COURSES",5,None)["selected"] == []
    best=RetakeService.recommend(rows,"MAX_GPA_GAIN_WITHIN_LIMIT",3,None)
    assert [r["course_code"] for r in best["selected"]] == ["A"]


def test_study_plan_respects_arbitrary_credit_limit():
    rows=[{"code":"A","credits":4,"priority":2},{"code":"B","credits":3,"priority":1},{"code":"C","credits":3,"priority":1}]
    result=StudyPlanService.build(rows,7,2,"BALANCED")
    assert result["status"] == "OK" and all(s["credits"] <= 7 for s in result["semesters"])


def test_study_plan_reports_infeasible():
    rows=[{"code":"A","credits":8,"priority":1}]
    result=StudyPlanService.build(rows,7,1,"BALANCED")
    assert result["status"] == "INFEASIBLE" and result["unassigned"] == ["A"]


def test_study_plan_increases_dynamic_horizon_for_bin_packing():
    rows=[{"code":c,"credits":6,"priority":1} for c in "ABCD"]
    result=StudyPlanService.build(rows,10,None,"FASTEST_GRADUATION")
    assert result["status"] == "OK" and len(result["semesters"]) == 4


def test_study_plan_backtracking_avoids_greedy_false_negative():
    rows=[{"code":"A","credits":4,"priority":10},{"code":"B","credits":4,"priority":10},{"code":"C","credits":6,"priority":1},{"code":"D","credits":6,"priority":1}]
    result=StudyPlanService.build(rows,10,2,"BALANCED")
    assert result["status"] == "OK"
    assert sorted(s["credits"] for s in result["semesters"]) == [10,10]


def test_study_plan_mode_affects_order_and_unknown_mode_rejected():
    rows=[{"code":"CAREER","credits":3,"priority":1,"career_relevance":1},{"code":"REQUIRED","credits":3,"priority":5,"career_relevance":0}]
    career=StudyPlanService.build(rows,3,2,"CAREER_FOCUSED")
    balanced=StudyPlanService.build(rows,3,2,"BALANCED")
    assert career["semesters"][0]["courses"][0]["code"] == "CAREER"
    assert balanced["semesters"][0]["courses"][0]["code"] == "REQUIRED"
    assert StudyPlanService.build(rows,6,1,"MAGIC")["status"] == "UNSUPPORTED"
