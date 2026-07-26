from pathlib import Path

import pandas as pd
import pytest


def demo_frames() -> dict[str, pd.DataFrame]:
    """Return a small, deterministic relational OULAD dataset for tests and demos."""
    courses = [
        {"code_module": "AAA", "code_presentation": "2013J", "module_presentation_length": 268},
        {"code_module": "BBB", "code_presentation": "2014J", "module_presentation_length": 262},
    ]
    assessments: list[dict[str, object]] = []
    student_info: list[dict[str, object]] = []
    registrations: list[dict[str, object]] = []
    student_assessments: list[dict[str, object]] = []
    student_vle: list[dict[str, object]] = []
    vle: list[dict[str, object]] = []
    results = ["Pass", "Fail", "Withdrawn", "Distinction"]

    for course_index, course in enumerate(courses):
        module = str(course["code_module"])
        presentation = str(course["code_presentation"])
        early_assessment = 1000 + course_index * 10
        late_assessment = early_assessment + 1
        site = 500 + course_index
        assessments.extend(
            [
                {
                    "code_module": module,
                    "code_presentation": presentation,
                    "id_assessment": early_assessment,
                    "assessment_type": "TMA",
                    "date": 10,
                    "weight": 30.0,
                },
                {
                    "code_module": module,
                    "code_presentation": presentation,
                    "id_assessment": late_assessment,
                    "assessment_type": "Exam",
                    "date": 35,
                    "weight": 70.0,
                },
            ]
        )
        vle.append(
            {
                "id_site": site,
                "code_module": module,
                "code_presentation": presentation,
                "activity_type": "resource",
                "week_from": 0,
                "week_to": 38,
            }
        )

        for offset in range(40):
            student = 10_000 + course_index * 100 + offset
            final_result: str | None = results[offset % len(results)]
            if course_index == 1 and offset == 39:
                final_result = None
            student_info.append(
                {
                    "code_module": module,
                    "code_presentation": presentation,
                    "id_student": student,
                    "gender": "M" if offset < 25 else "F",
                    "region": "Scotland" if offset < 32 else "North Region",
                    "highest_education": "A Level or Equivalent",
                    "imd_band": "20-30%",
                    "age_band": "0-35",
                    "num_of_prev_attempts": offset % 3,
                    "studied_credits": 60,
                    "disability": "N",
                    "final_result": final_result,
                }
            )
            registrations.append(
                {
                    "code_module": module,
                    "code_presentation": presentation,
                    "id_student": student,
                    "date_registration": -14 + (offset % 7),
                    "date_unregistration": "",
                }
            )
            student_assessments.extend(
                [
                    {
                        "id_assessment": early_assessment,
                        "id_student": student,
                        "date_submitted": 10,
                        "is_banked": 0,
                        "score": 50 + (offset % 45),
                    },
                    {
                        "id_assessment": late_assessment,
                        "id_student": student,
                        "date_submitted": 37,
                        "is_banked": 0,
                        "score": 45 + (offset % 50),
                    },
                ]
            )
            student_vle.extend(
                [
                    {
                        "code_module": module,
                        "code_presentation": presentation,
                        "id_student": student,
                        "id_site": site,
                        "date": 7,
                        "sum_click": 2 + (offset % 5),
                    },
                    {
                        "code_module": module,
                        "code_presentation": presentation,
                        "id_student": student,
                        "id_site": site,
                        "date": 21,
                        "sum_click": 1 + (offset % 4),
                    },
                ]
            )

    return {
        "courses.csv": pd.DataFrame(courses),
        "assessments.csv": pd.DataFrame(assessments),
        "studentAssessment.csv": pd.DataFrame(student_assessments),
        "studentInfo.csv": pd.DataFrame(student_info),
        "studentRegistration.csv": pd.DataFrame(registrations),
        "studentVle.csv": pd.DataFrame(student_vle),
        "vle.csv": pd.DataFrame(vle),
    }


def write_demo_data(destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    for filename, frame in demo_frames().items():
        frame.to_csv(destination / filename, index=False)
    return destination


@pytest.fixture
def demo_data_dir(tmp_path: Path) -> Path:
    return write_demo_data(tmp_path / "demo")
