"""Sample document + questions for the eval suite.

The sample document is a short set of science and general-knowledge
notes written for this project. The 45 questions cover four kinds:
direct, paraphrased (different words, same meaning), multi-hop
(combining two facts) and unanswerable (the answer is deliberately
NOT in the document; the correct behaviour is to refuse).

Answerable questions carry expected keywords: words that must appear
in the retrieved chunks (retrieval hit / MRR) and in the generated
answer (answer score). Unanswerable questions have no keywords and
are scored on correct refusal instead.

This is a small, fixed test set. It measures this sample only; it is
not a claim about accuracy on arbitrary documents.
"""

SAMPLE_DOCUMENT_TITLE = "Science and General Knowledge Notes (sample)"

SAMPLE_PAGES: list[tuple[int, str]] = [
    (
        1,
        "Photosynthesis is the process by which green plants make their own "
        "food. Using sunlight, water and carbon dioxide, plants produce "
        "glucose and release oxygen into the air. The green pigment "
        "chlorophyll, found inside chloroplasts in leaf cells, absorbs "
        "sunlight and drives this reaction. Photosynthesis is the main "
        "reason the Earth's atmosphere contains oxygen for animals to breathe.",
    ),
    (
        1,
        "Gravity is a force of attraction between objects that have mass. "
        "Isaac Newton described gravity in the seventeenth century after "
        "observing an apple fall from a tree. On Earth, gravity pulls "
        "objects toward the planet's centre with an acceleration of about "
        "9.8 metres per second squared. The Moon's gravity is weaker, "
        "about one sixth of Earth's, which is why astronauts can jump so "
        "high on the lunar surface.",
    ),
    (
        2,
        "The water cycle describes how water moves continuously between "
        "the Earth and the atmosphere. Evaporation turns liquid water from "
        "oceans, lakes and rivers into vapour. The vapour rises, cools and "
        "condenses into clouds. Precipitation then returns water to the "
        "ground as rain or snow, and collection gathers it in rivers, "
        "lakes and underground reservoirs, where the cycle begins again.",
    ),
    (
        2,
        "The human heart is a muscular organ that pumps blood around the "
        "body. It has four chambers: two atria on top and two ventricles "
        "below. The right side of the heart sends oxygen-poor blood to the "
        "lungs, while the left side pumps oxygen-rich blood to the rest of "
        "the body. A healthy adult heart beats about 60 to 100 times per "
        "minute at rest.",
    ),
    (
        3,
        "India's space agency ISRO launched Chandrayaan-3 in July 2023. "
        "Its Vikram lander made a soft landing near the Moon's south pole "
        "on 23 August 2023, making India the first country to land in that "
        "region. The Pragyan rover then explored the lunar surface, "
        "studying soil composition and searching for signs of water ice "
        "in the permanently shadowed craters.",
    ),
    (
        3,
        "A computer stores information in binary, using only two digits: "
        "0 and 1. Each binary digit is called a bit, and eight bits make "
        "one byte. The central processing unit, or CPU, performs "
        "calculations and runs program instructions. RAM is fast, "
        "temporary memory that holds data while programs are running, "
        "while a solid state drive keeps files permanently even when the "
        "power is switched off.",
    ),
    (
        4,
        "The French Revolution began in 1789 and dramatically changed "
        "France. Citizens, angered by high taxes and inequality, demanded "
        "liberty, equality and fraternity. The storming of the Bastille "
        "prison on 14 July 1789 became a famous symbol of the revolution. "
        "King Louis XVI was eventually executed in 1793, and France moved "
        "toward becoming a republic.",
    ),
    (
        4,
        "Mount Everest is the highest mountain on Earth, rising about "
        "8849 metres above sea level. It stands in the Himalayas on the "
        "border between Nepal and China. Edmund Hillary and Tenzing Norgay "
        "became the first people confirmed to reach the summit in 1953. "
        "Climbers face thin air, freezing temperatures and dangerous "
        "icefalls on the route to the top.",
    ),
    (
        5,
        "Vaccines train the immune system to recognise and fight a "
        "disease before it can make a person seriously ill. A vaccine "
        "contains a weakened, inactivated or partial form of a germ, so "
        "the body learns to produce antibodies safely. Edward Jenner "
        "developed the first vaccine against smallpox in 1796. Vaccination "
        "has since helped eliminate smallpox and greatly reduce polio "
        "around the world.",
    ),
    (
        5,
        "The Amazon rainforest, often called the lungs of the Earth, "
        "covers much of South America and is home to an extraordinary "
        "variety of plants and animals. The Amazon River carries more "
        "water than any other river on the planet. Deforestation, mainly "
        "for farming and logging, threatens this ecosystem and releases "
        "stored carbon dioxide, which contributes to climate change.",
    ),
]

# Each item: question, category, answerable flag, and (for answerable
# questions) keywords a correct retrieval/answer must contain.
EVAL_QUESTIONS: list[dict] = [
    {
        "question": "What pigment helps plants absorb sunlight for photosynthesis?",
        "category": "direct",
        "answerable": True,
        "expected_keywords": ["chlorophyll"],
    },
    {
        "question": "What gas do plants release during photosynthesis?",
        "category": "direct",
        "answerable": True,
        "expected_keywords": ["oxygen"],
    },
    {
        "question": "Who described gravity after seeing an apple fall?",
        "category": "direct",
        "answerable": True,
        "expected_keywords": ["newton"],
    },
    {
        "question": "What is the acceleration due to gravity on Earth?",
        "category": "direct",
        "answerable": True,
        "expected_keywords": ["9.8"],
    },
    {
        "question": "What are the stages of the water cycle?",
        "category": "direct",
        "answerable": True,
        "expected_keywords": ["evaporation", "condenses", "precipitation"],
    },
    {
        "question": "How many chambers does the human heart have?",
        "category": "direct",
        "answerable": True,
        "expected_keywords": ["four", "atria", "ventricles"],
    },
    {
        "question": "How many times does a healthy adult heart beat per minute at rest?",
        "category": "direct",
        "answerable": True,
        "expected_keywords": ["60", "100"],
    },
    {
        "question": "When did Chandrayaan-3 land near the Moon's south pole?",
        "category": "direct",
        "answerable": True,
        "expected_keywords": ["2023", "vikram"],
    },
    {
        "question": "What was the name of the Chandrayaan-3 rover?",
        "category": "direct",
        "answerable": True,
        "expected_keywords": ["pragyan"],
    },
    {
        "question": "How many bits make one byte in a computer?",
        "category": "direct",
        "answerable": True,
        "expected_keywords": ["eight", "byte"],
    },
    {
        "question": "What is the difference between RAM and a solid state drive?",
        "category": "direct",
        "answerable": True,
        "expected_keywords": ["ram", "temporary", "permanently"],
    },
    {
        "question": "In which year did the French Revolution begin?",
        "category": "direct",
        "answerable": True,
        "expected_keywords": ["1789", "bastille"],
    },
    {
        "question": "Who first reached the summit of Mount Everest?",
        "category": "direct",
        "answerable": True,
        "expected_keywords": ["hillary", "tenzing"],
    },
    {
        "question": "Who developed the first vaccine and against which disease?",
        "category": "direct",
        "answerable": True,
        "expected_keywords": ["jenner", "smallpox"],
    },
    {
        "question": "Why is deforestation in the Amazon rainforest dangerous?",
        "category": "direct",
        "answerable": True,
        "expected_keywords": ["carbon dioxide", "climate"],
    },
    # --- direct (continued) -------------------------------------------
    {
        "question": "Where inside leaf cells is chlorophyll found?",
        "category": "direct",
        "answerable": True,
        "expected_keywords": ["chloroplasts"],
    },
    {
        "question": "Which side of the heart pumps oxygen-rich blood to the body?",
        "category": "direct",
        "answerable": True,
        "expected_keywords": ["left"],
    },
    {
        "question": "What did the Pragyan rover study on the lunar surface?",
        "category": "direct",
        "answerable": True,
        "expected_keywords": ["soil", "water ice"],
    },
    {
        "question": "How high is Mount Everest above sea level?",
        "category": "direct",
        "answerable": True,
        "expected_keywords": ["8849"],
    },
    {
        "question": "What is special about the amount of water the Amazon River carries?",
        "category": "direct",
        "answerable": True,
        "expected_keywords": ["more water"],
    },
    # --- paraphrased: different words, same meaning -------------------
    {
        "question": "Which green substance in leaves captures light so plants can make food?",
        "category": "paraphrased",
        "answerable": True,
        "expected_keywords": ["chlorophyll"],
    },
    {
        "question": "Why can astronauts leap much higher on the Moon than on Earth?",
        "category": "paraphrased",
        "answerable": True,
        "expected_keywords": ["weaker", "one sixth"],
    },
    {
        "question": "What brings water back to the ground as rain or snow?",
        "category": "paraphrased",
        "answerable": True,
        "expected_keywords": ["precipitation"],
    },
    {
        "question": "Which organ pushes blood around the body, and what are its four sections called?",
        "category": "paraphrased",
        "answerable": True,
        "expected_keywords": ["atria", "ventricles"],
    },
    {
        "question": "Which Indian spacecraft touched down close to the lunar south pole in 2023?",
        "category": "paraphrased",
        "answerable": True,
        "expected_keywords": ["vikram", "chandrayaan-3"],
    },
    {
        "question": "What tiny unit of computer information do eight of them form a byte?",
        "category": "paraphrased",
        "answerable": True,
        "expected_keywords": ["bit"],
    },
    {
        "question": "Which part of a computer does calculations and runs program instructions?",
        "category": "paraphrased",
        "answerable": True,
        "expected_keywords": ["cpu"],
    },
    {
        "question": "What ideals did French citizens demand during the revolution?",
        "category": "paraphrased",
        "answerable": True,
        "expected_keywords": ["liberty", "equality", "fraternity"],
    },
    {
        "question": "What dangers do climbers face on the way to the top of Everest?",
        "category": "paraphrased",
        "answerable": True,
        "expected_keywords": ["thin air", "icefalls"],
    },
    {
        "question": "How do vaccines prepare the body to fight a disease safely?",
        "category": "paraphrased",
        "answerable": True,
        "expected_keywords": ["antibodies", "immune"],
    },
    # --- multi-hop: combine two facts (often two chunks) --------------
    {
        "question": "Plants release a gas during photosynthesis; the left side of the heart pumps blood rich in which gas?",
        "category": "multi_hop",
        "answerable": True,
        "expected_keywords": ["oxygen"],
    },
    {
        "question": "Gravity on the Moon is weaker than on Earth; what was the name of the lander that landed near its south pole?",
        "category": "multi_hop",
        "answerable": True,
        "expected_keywords": ["vikram", "one sixth"],
    },
    {
        "question": "How high is Everest, and in which year was its summit first reached?",
        "category": "multi_hop",
        "answerable": True,
        "expected_keywords": ["8849", "1953"],
    },
    {
        "question": "Who made the first vaccine, in which year, and which disease did vaccination help eliminate?",
        "category": "multi_hop",
        "answerable": True,
        "expected_keywords": ["jenner", "1796", "smallpox"],
    },
    {
        "question": "Deforestation releases a gas that plants use in photosynthesis; which gas is it?",
        "category": "multi_hop",
        "answerable": True,
        "expected_keywords": ["carbon dioxide"],
    },
    # --- unanswerable: answer is NOT in the document ------------------
    # Correct behaviour is to refuse, not to guess. Some share words
    # with the document (Moon, fall, symbol, country) on purpose:
    # those near-misses are the hard cases for a keyword retriever.
    {
        "question": "What is the capital city of Japan?",
        "category": "unanswerable",
        "answerable": False,
        "expected_keywords": [],
    },
    {
        "question": "Who wrote the play Romeo and Juliet?",
        "category": "unanswerable",
        "answerable": False,
        "expected_keywords": [],
    },
    {
        "question": "What is the chemical symbol for gold?",
        "category": "unanswerable",
        "answerable": False,
        "expected_keywords": [],
    },
    {
        "question": "How many moons does Jupiter have?",
        "category": "unanswerable",
        "answerable": False,
        "expected_keywords": [],
    },
    {
        "question": "In which year did humans first land on the Moon?",
        "category": "unanswerable",
        "answerable": False,
        "expected_keywords": [],
    },
    {
        "question": "Who painted the Mona Lisa?",
        "category": "unanswerable",
        "answerable": False,
        "expected_keywords": [],
    },
    {
        "question": "What is the population of Brazil?",
        "category": "unanswerable",
        "answerable": False,
        "expected_keywords": [],
    },
    {
        "question": "How do antibiotics treat a bacterial infection?",
        "category": "unanswerable",
        "answerable": False,
        "expected_keywords": [],
    },
    {
        "question": "What caused the fall of the Roman Empire?",
        "category": "unanswerable",
        "answerable": False,
        "expected_keywords": [],
    },
    {
        "question": "Which country won the FIFA World Cup in 2022?",
        "category": "unanswerable",
        "answerable": False,
        "expected_keywords": [],
    },
]
