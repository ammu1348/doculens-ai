"""Sample document + questions for the eval suite.

The sample document is a short set of science and general-knowledge
notes written for this project. Each question has expected keywords:
words that must appear in the retrieved chunks (retrieval hit) and in
the generated answer (answer score) for the question to pass.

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

# Each item: question + keywords a correct retrieval/answer must contain.
EVAL_QUESTIONS: list[dict] = [
    {
        "question": "What pigment helps plants absorb sunlight for photosynthesis?",
        "expected_keywords": ["chlorophyll"],
    },
    {
        "question": "What gas do plants release during photosynthesis?",
        "expected_keywords": ["oxygen"],
    },
    {
        "question": "Who described gravity after seeing an apple fall?",
        "expected_keywords": ["newton"],
    },
    {
        "question": "What is the acceleration due to gravity on Earth?",
        "expected_keywords": ["9.8"],
    },
    {
        "question": "What are the stages of the water cycle?",
        "expected_keywords": ["evaporation", "condenses", "precipitation"],
    },
    {
        "question": "How many chambers does the human heart have?",
        "expected_keywords": ["four", "atria", "ventricles"],
    },
    {
        "question": "How many times does a healthy adult heart beat per minute at rest?",
        "expected_keywords": ["60", "100"],
    },
    {
        "question": "When did Chandrayaan-3 land near the Moon's south pole?",
        "expected_keywords": ["2023", "vikram"],
    },
    {
        "question": "What was the name of the Chandrayaan-3 rover?",
        "expected_keywords": ["pragyan"],
    },
    {
        "question": "How many bits make one byte in a computer?",
        "expected_keywords": ["eight", "byte"],
    },
    {
        "question": "What is the difference between RAM and a solid state drive?",
        "expected_keywords": ["ram", "temporary", "permanently"],
    },
    {
        "question": "In which year did the French Revolution begin?",
        "expected_keywords": ["1789", "bastille"],
    },
    {
        "question": "Who first reached the summit of Mount Everest?",
        "expected_keywords": ["hillary", "tenzing"],
    },
    {
        "question": "Who developed the first vaccine and against which disease?",
        "expected_keywords": ["jenner", "smallpox"],
    },
    {
        "question": "Why is deforestation in the Amazon rainforest dangerous?",
        "expected_keywords": ["carbon dioxide", "climate"],
    },
]
