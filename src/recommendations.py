def intervention(risk):

    if risk == "High":

        return [
            "Immediate counselling session",
            "Schedule meeting with parents",
            "Weekly attendance monitoring",
            "Assign academic mentor",
            "Provide financial support if required"
        ]

    elif risk == "Medium":

        return [
            "Monthly counselling",
            "Extra tutorial classes",
            "Parent follow-up",
            "Encourage extracurricular participation"
        ]

    return [
        "Maintain current performance",
        "Recognize academic achievement",
        "Promote peer mentoring"
    ]

