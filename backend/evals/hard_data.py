"""Harder, messier eval corpus (Improvement Step 1).

The original 45-question set is a clean sample: one topic per chunk,
distinctive keywords, easy retrieval (hit@3 100%). Real documents are
not like that. This corpus is deliberately messy, in the ways real
reports are messy:

- longer, multi-topic pages with tables written as text rows,
- repeated topics (revenue, range, audit scores) across many years,
- similar numbers and years (4,812 vs 4,821 vs 4,128; 2021-2024),
- similar names (Meera Shah vs Meera Shaikh; Arjun Rao vs Arjun Rane),
- the same metric reported for several entities side by side.

All companies, people and numbers are fictional, invented for this
eval. Questions are split into DEV and TEST sets deterministically:
within each category, questions alternate dev/test in listed order
(stratified, so both splits contain every category). Tuning (alpha,
refusal threshold) may use DEV only; TEST numbers are reported
separately and must never be tuned on. That rule is the point:
tuning on the test set is how fake 100% scores happen.
"""

HARD_DOCUMENT_TITLE = "Fictional Company Reports 2021-2024 (hard sample)"

HARD_PAGES: list[tuple[int, str]] = [
    (1, "Kaveri Motors annual report 2021. Revenue table 2021: "
        "Year | Revenue (lakh rupees) | Vehicles sold | Battery range km. "
        "2021 | 4,128 | 3,912 | 287. "
        "Kaveri Motors sold the K1 hatchback and the K2 sedan in 2021. "
        "The K1 battery range was 287 km in the 2021 test cycle. "
        "Chief executive Meera Shah said revenue growth was slow in 2021 "
        "because chip supply was limited. The audit score for the Pune "
        "plant was 81 out of 100 in 2021."),
    (2, "Kaveri Motors annual report 2022. Revenue table 2022: "
        "Year | Revenue (lakh rupees) | Vehicles sold | Battery range km. "
        "2022 | 4,812 | 4,205 | 312. "
        "Kaveri Motors launched the K2 sedan facelift in 2022. "
        "The K2 battery range was 312 km in the 2022 test cycle. "
        "Chief executive Meera Shah said revenue grew in 2022 after the "
        "chip shortage ended. The audit score for the Pune plant was "
        "84 out of 100 in 2022. The Nashik plant audit score was 79."),
    (3, "Kaveri Motors annual report 2023. Revenue table 2023: "
        "Year | Revenue (lakh rupees) | Vehicles sold | Battery range km. "
        "2023 | 4,821 | 4,520 | 321. "
        "Kaveri Motors launched the K3 SUV in 2023 with a larger battery. "
        "The K3 battery range was 321 km in the 2023 test cycle. "
        "Chief executive Meera Shah said revenue was almost flat in 2023 "
        "despite higher vehicle sales, because prices were cut. "
        "The audit score for the Pune plant was 88 out of 100 in 2023. "
        "The Nashik plant audit score was 86 in 2023."),
    (4, "Kaveri Motors annual report 2024. Revenue table 2024: "
        "Year | Revenue (lakh rupees) | Vehicles sold | Battery range km. "
        "2024 | 5,214 | 4,812 | 342. "
        "Kaveri Motors exported the K3 SUV to Nepal in 2024. "
        "The K3 battery range improved to 342 km in the 2024 test cycle "
        "after a software update. Chief executive Meera Shah retired in "
        "December 2024. The audit score for the Pune plant was 91 out "
        "of 100 in 2024. The Nashik plant audit score was 89 in 2024."),
    (5, "Northwind Textiles annual report 2022. Revenue table 2022: "
        "Year | Revenue (lakh rupees) | Garments sold | Export share. "
        "2022 | 2,418 | 9,120 | 31 percent. "
        "Northwind Textiles opened a dyeing unit in Surat in 2022. "
        "Finance chief Meera Shaikh said export orders from Europe fell "
        "in 2022. The audit score for the Surat plant was 76 out of "
        "100 in 2022. Water use per garment was 48 litres in 2022."),
    (6, "Northwind Textiles annual report 2023. Revenue table 2023: "
        "Year | Revenue (lakh rupees) | Garments sold | Export share. "
        "2023 | 2,481 | 9,210 | 34 percent. "
        "Northwind Textiles signed a recycling contract in 2023. "
        "Finance chief Meera Shaikh said revenue rose in 2023 because "
        "export share improved. The audit score for the Surat plant was "
        "82 out of 100 in 2023. Water use per garment fell to 41 litres "
        "in 2023 after the recycling plant opened."),
    (7, "Northwind Textiles annual report 2024. Revenue table 2024: "
        "Year | Revenue (lakh rupees) | Garments sold | Export share. "
        "2024 | 2,814 | 9,812 | 38 percent. "
        "Northwind Textiles opened a second dyeing unit in 2024. "
        "Finance chief Meera Shaikh said the 2024 revenue jump came from "
        "a large hotel uniform order. The audit score for the Surat "
        "plant was 85 out of 100 in 2024. Water use per garment was "
        "39 litres in 2024."),
    (8, "Leadership directory 2024. Meera Shah is chief executive of "
        "Kaveri Motors and joined in 2019. Meera Shaikh is finance chief "
        "of Northwind Textiles and joined in 2020. Arjun Rao leads "
        "battery engineering at Kaveri Motors since 2021. Arjun Rane "
        "leads dyeing operations at Northwind Textiles since 2022. "
        "Priya Nair heads quality audits for both companies since 2023. "
        "Priya Nair reported that audit scores improved every year."),
    (9, "Battery test summary, all models. Model | Range km | Charge "
        "time minutes | Battery size kWh. K1 | 287 | 52 | 31. "
        "K2 | 312 | 48 | 36. K3 2023 | 321 | 44 | 40. "
        "K3 2024 | 342 | 41 | 40. The K3 charge time fell from 44 "
        "minutes to 41 minutes after the 2024 software update, while "
        "the battery size stayed at 40 kWh. Arjun Rao said the range "
        "gain came from motor efficiency, not a bigger battery."),
    (10, "City Care Hospital yearly summary. Year | Beds | Patients "
         "treated | Average stay days. 2022 | 240 | 18,240 | 4.2. "
         "2023 | 260 | 19,420 | 4.0. 2024 | 260 | 21,240 | 3.8. "
         "City Care Hospital added an intensive care unit in 2023, "
         "raising beds from 240 to 260. The average stay fell to 3.8 "
         "days in 2024. The hospital audit score was 87 in 2023 and "
         "90 in 2024."),
    (11, "Riverdale School admissions summary. Year | Applications | "
         "Seats | Scholarships. 2022 | 1,240 | 320 | 48. "
         "2023 | 1,420 | 340 | 52. 2024 | 1,240 | 360 | 61. "
         "Riverdale School added a science wing in 2024, raising seats "
         "to 360. Scholarships rose to 61 in 2024. Applications in "
         "2024 were the same as in 2022, at 1,240."),
    (12, "Pricing plans compared, January 2024. Plan | Monthly price "
         "rupees | Storage GB | Support hours. Basic | 499 | 50 | 8. "
         "Standard | 949 | 200 | 12. Premium | 1,499 | 500 | 24. "
         "The Standard plan price rose from 899 rupees in 2023 to 949 "
         "rupees in 2024. Premium storage doubled from 250 GB to 500 GB "
         "in 2024. Basic storage stayed at 50 GB."),
    (13, "2024 highlights at a glance. Revenue figures mentioned this "
         "year include 4,812 and 4,821 and 2,481 and 2,418 lakh rupees "
         "across group companies. Audit scores mentioned include 88 "
         "and 85 and 91 and 82. Battery range figures include 287 and "
         "312 and 321 and 342 km across models. This summary page "
         "repeats headline numbers without saying which year or "
         "company each number belongs to."),
    (14, "People mentioned in this report include Meera Shah, Meera "
         "Shaikh, Arjun Rao and Arjun Rane. Years covered are 2021, "
         "2022, 2023 and 2024. Plants mentioned are Pune, Nashik and "
         "Surat. Models mentioned are K1, K2 and K3. This index page "
         "lists names and years without roles, scores or results."),
]

# category: direct / paraphrased / table / unanswerable.
# expected_keywords: the exact value a correct retrieval must surface.
HARD_QUESTIONS: list[dict] = [
    # --- direct, similar numbers/years -------------------------------
    {"question": "What was Kaveri Motors revenue in 2022?",
     "category": "direct", "answerable": True,
     "expected_keywords": ["4,812"], "expected_pages": [2]},
    {"question": "What was Kaveri Motors revenue in 2023?",
     "category": "direct", "answerable": True,
     "expected_keywords": ["4,821"], "expected_pages": [3]},
    {"question": "How many vehicles did Kaveri Motors sell in 2024?",
     "category": "direct", "answerable": True,
     "expected_keywords": ["4,812"], "expected_pages": [4]},
    {"question": "What was Northwind Textiles revenue in 2023?",
     "category": "direct", "answerable": True,
     "expected_keywords": ["2,481"], "expected_pages": [6]},
    {"question": "What was the Pune plant audit score in 2023?",
     "category": "direct", "answerable": True,
     "expected_keywords": ["88"], "expected_pages": [3]},
    {"question": "What was the Surat plant audit score in 2024?",
     "category": "direct", "answerable": True,
     "expected_keywords": ["85"], "expected_pages": [7]},
    {"question": "How many beds did City Care Hospital have in 2023?",
     "category": "direct", "answerable": True,
     "expected_keywords": ["260"], "expected_pages": [10]},
    {"question": "How many scholarships did Riverdale School give in 2024?",
     "category": "direct", "answerable": True,
     "expected_keywords": ["61"], "expected_pages": [11]},
    # --- table lookup -------------------------------------------------
    {"question": "In the battery table, what is the charge time of the K2?",
     "category": "table", "answerable": True,
     "expected_keywords": ["48"], "expected_pages": [9]},
    {"question": "In the pricing table, how much storage does Premium give?",
     "category": "table", "answerable": True,
     "expected_keywords": ["500"], "expected_pages": [12]},
    {"question": "In the hospital table, how many patients were treated in 2024?",
     "category": "table", "answerable": True,
     "expected_keywords": ["21,240"], "expected_pages": [10]},
    {"question": "In the admissions table, how many seats were there in 2023?",
     "category": "table", "answerable": True,
     "expected_keywords": ["340"], "expected_pages": [11]},
    {"question": "In the Northwind table, what was export share in 2022?",
     "category": "table", "answerable": True,
     "expected_keywords": ["31 percent"], "expected_pages": [5]},
    {"question": "In the Kaveri table, what was battery range in 2021?",
     "category": "table", "answerable": True,
     "expected_keywords": ["287"], "expected_pages": [1]},
    # --- paraphrased / similar names ----------------------------------
    {"question": "Who runs the car company, and when did she join?",
     "category": "paraphrased", "answerable": True,
     "expected_keywords": ["meera shah", "2019"], "expected_pages": [8]},
    {"question": "Who looks after money at the textile company?",
     "category": "paraphrased", "answerable": True,
     "expected_keywords": ["meera shaikh"], "expected_pages": [8]},
    {"question": "Which Arjun works on batteries?",
     "category": "paraphrased", "answerable": True,
     "expected_keywords": ["arjun rao"], "expected_pages": [8]},
    {"question": "Which Arjun works on dyeing?",
     "category": "paraphrased", "answerable": True,
     "expected_keywords": ["arjun rane"], "expected_pages": [8]},
    {"question": "Why did the SUV go further on a charge in 2024 without a bigger battery?",
     "category": "paraphrased", "answerable": True,
     "expected_keywords": ["motor efficiency"], "expected_pages": [9]},
    {"question": "How much water did each garment need after recycling started?",
     "category": "paraphrased", "answerable": True,
     "expected_keywords": ["41 litres"], "expected_pages": [6]},
    {"question": "Why was car revenue almost flat in 2023 even though more vehicles sold?",
     "category": "paraphrased", "answerable": True,
     "expected_keywords": ["prices were cut"], "expected_pages": [3]},
    {"question": "What made textile revenue jump in 2024?",
     "category": "paraphrased", "answerable": True,
     "expected_keywords": ["hotel uniform"], "expected_pages": [7]},
    # --- multi-hop across repeated topics -----------------------------
    {"question": "Kaveri revenue in 2022 and Northwind revenue in 2022: which was higher and by how much in the tables?",
     "category": "multi_hop", "answerable": True,
     "expected_keywords": ["4,812", "2,418"], "expected_pages": [2, 5]},
    {"question": "How did the K3 range change from 2023 to 2024?",
     "category": "multi_hop", "answerable": True,
     "expected_keywords": ["321", "342"], "expected_pages": [3, 4]},
    {"question": "Hospital beds in 2022 and 2023: what changed and why?",
     "category": "multi_hop", "answerable": True,
     "expected_keywords": ["240", "260", "intensive care"], "expected_pages": [10]},
    {"question": "School applications in 2022 and 2024 were equal; what was the number?",
     "category": "multi_hop", "answerable": True,
     "expected_keywords": ["1,240"], "expected_pages": [11]},
    # --- unanswerable near-misses --------------------------------------
    {"question": "What was Kaveri Motors revenue in 2020?",
     "category": "unanswerable", "answerable": False,
     "expected_keywords": []},
    {"question": "What was Northwind Textiles revenue in 2021?",
     "category": "unanswerable", "answerable": False,
     "expected_keywords": []},
    {"question": "Who is the chief executive of Northwind Textiles?",
     "category": "unanswerable", "answerable": False,
     "expected_keywords": []},
    {"question": "What was the Nashik plant audit score in 2022?",
     "category": "unanswerable", "answerable": False,
     "expected_keywords": []},
    {"question": "How many patients did City Care Hospital treat in 2021?",
     "category": "unanswerable", "answerable": False,
     "expected_keywords": []},
    {"question": "What is the price of the K3 SUV in 2024?",
     "category": "unanswerable", "answerable": False,
     "expected_keywords": []},
    {"question": "How many employees does Kaveri Motors have?",
     "category": "unanswerable", "answerable": False,
     "expected_keywords": []},
    {"question": "What was Riverdale School scholarship count in 2021?",
     "category": "unanswerable", "answerable": False,
     "expected_keywords": []},
]


def split_questions(questions: list[dict] | None = None) -> list[dict]:
    """Return copies with a deterministic stratified dev/test split.

    Within each category, questions alternate dev, test, dev, test...
    in listed order, so both splits contain every category and the
    split never changes between runs. Tuning uses dev only.
    """
    source = HARD_QUESTIONS if questions is None else questions
    counters: dict[str, int] = {}
    out = []
    for item in source:
        category = item.get("category", "direct")
        index = counters.get(category, 0)
        counters[category] = index + 1
        out.append({**item, "split": "dev" if index % 2 == 0 else "test"})
    return out
