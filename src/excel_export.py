import pandas as pd

def export_prediction(data):

    df = pd.DataFrame(data)

    df.to_excel(
        "exports/student_prediction.xlsx",
        index=False
    )

