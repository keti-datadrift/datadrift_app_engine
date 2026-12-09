"""Frozen protocol for the five-mood axis alignment experiment.

Date: 2026-10-27

Prompt lists, ranks, the apparel sample rule, opposing pairs, and the Google
query strings are fixed before any score is computed.
"""

from __future__ import annotations

import os

DATE = "2026-10-27"
SEED = 42
SAMPLE_N = 2000
SVD_RANKS = (4, 8)
PRIMARY_RANK = 4
MIX_ALPHAS = (0.3, 0.5)
LOO_MIN_ACCURACY = 0.85
MODEL_ID = "Marqo/marqo-fashionSigLIP"
APPAREL_FAMILIES = ("tops", "outerwear", "bottoms", "dresses")
RETAIL_ROOT = os.environ.get("DATADRIFT_RETAIL_ROOT", "data/retail_images")
PROJECT_ID = "mood_axis-20261023"
MASK_PROJECT_ID = "mood_axis_mask"
REF_PROJECT_ID = "mood_axis_refcombine"
REF_TRAIN_N = 20
OPT_PROJECT_ID = "mood_axis_opt"
OPT_SEEDS = (42, 7, 13, 21, 99, 101, 202, 303, 404, 505)
OPT_SEEDS_30 = (
    42, 7, 13, 21, 99, 101, 202, 303, 404, 505,
    606, 707, 808, 909, 1010, 1111, 1212, 1313, 1414, 1515,
    1616, 1717, 1818, 1919, 2020, 2121, 2222, 2323, 2424, 2525,
)
OPT_IMG_COUNTS = (2, 3, 5, 8, 12, 16, 20)
OPT_TXT_COUNTS = (4, 8, 12, 16, 20, 24)
OPT_ALPHAS = (0.0, 0.2, 0.3, 0.4, 0.45, 0.48, 0.50, 0.52, 0.55, 0.6, 0.7, 0.8, 1.0)
EXPANDED_REF_PER_MOOD = 250
EXPANDED_TRAIN_PER_MOOD = 200
EXPANDED_HOLDOUT_PER_MOOD = 50
OPT_GRID_IMG_COUNTS = (2, 4, 8, 12, 16, 20, 30, 40, 60, 80, 100, 120, 160, 200)
OPT_GRID_TXT_COUNTS = (2, 4, 6, 8, 12, 16, 20, 24, 30, 36, 48)
OPT_FINE_ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.35, 0.40, 0.43, 0.45, 0.47, 0.50, 0.52, 0.55, 0.60, 0.70, 0.85, 1.0)
GALLERY_TOP = 12
GALLERY_BOTTOM = 12
GALLERY_MID = 8
GOOGLE_MAX_PER_QUERY = 40
GOOGLE_MIN_PER_QUERY = 20
GOOGLE_EDGE = 384

MOODS = ("minimal", "street", "techwear", "grunge", "classic")

MOOD_KO = {
    "minimal": "미니멀 / 놈코어",
    "street": "스트리트",
    "techwear": "테크웨어 / 고프코어",
    "grunge": "빈티지 / 그런지",
    "classic": "클래식 / 프레피",
}

GOOGLE_QUERIES = {
    "minimal": "미니멀 패션",
    "street": "스트리트 패션",
    "techwear": "테크웨어",
    "grunge": "그런지 패션",
    "classic": "클래식 패션",
}

# Pairs named in the plan. Correlations are reported on these axes.
OPPOSING_PAIRS = (
    ("minimal", "grunge"),
    ("minimal", "techwear"),
    ("street", "classic"),
    ("grunge", "classic"),
    ("techwear", "classic"),
)

PROMPTS: dict[str, list[str]] = {
    "minimal": [
        "a full-body photo of a minimal fashion outfit",
        "a styled outfit with a normcore aesthetic",
        "quiet simple clothing with almost no decoration",
        "an understated monochrome look with clean lines",
        "a plain white t-shirt with straight black trousers and clean white sneakers",
        "a beige crewneck and tailored wool trousers with no logos",
        "a black slim knit and gray slacks with plain leather shoes",
        "an ivory shirt tucked into straight trousers",
        "a gray sweatshirt with no print and dark straight jeans",
        "a navy fine-knit polo and chinos without any pattern",
        "a white shirt under a collarless jacket and black trousers",
        "a matte black top and plain trousers without graphics",
        "a cream knit set with a smooth surface and no patterns",
        "a charcoal overcoat over a plain tee and straight pants",
        "unadorned white sneakers with a solid gray outfit",
        "a boxy plain cotton shirt and tailored shorts",
        "a smooth shirt with no pockets, no logos, and no hardware",
        "a monochrome layered look of tee, shirt, and trousers in gray",
        "a straight coat with no straps and no visible buckles",
        "a pale blue oxford with no pattern and navy chinos",
        "a simple black column dress with no trim",
        "flat leather shoes with a logo-free neutral outfit",
        "a cropped plain jacket over a solid tee and straight pants",
        "sand-colored trousers and a white tank with a quiet silhouette",
    ],
    "street": [
        "a full-body photo of an authentic street fashion outfit",
        "a styled outfit with a streetwear aesthetic",
        "bold casual clothing with a loose urban silhouette",
        "a graphic street look worn with sneakers and a cap",
        "an oversized graphic hoodie with wide denim and skate sneakers",
        "a layered tee under an open shirt, baggy pants, and a baseball cap",
        "a typography sweatshirt with cargo shorts and high-top sneakers",
        "a loose black hoodie, stacked jeans, and chunky sneakers",
        "a graphic tee, long shorts, high socks, and sneakers",
        "a beanie, an oversized crewneck, and loose jeans",
        "an open flannel over a printed tee with baggy pants and sneakers",
        "a boxy jacket, a logo tee, wide trousers, and a crossbody bag",
        "dropped-shoulder sweatshirt, parachute pants, and skate shoes",
        "a sleeveless jersey layered over a long-sleeve tee and loose denim",
        "an oversized polo, pleat-free wide pants, and retro sneakers",
        "a hood up, a long graphic tee, and sagging wide jeans",
        "a bomber jacket over a printed hoodie and cargo pants",
        "a track jacket, a graphic tee, and baggy sweatpants with sneakers",
        "a cap, silver chain, oversized black tee, and loose gray pants",
        "color-blocked wind pants with a graphic tee and skate shoes",
        "a cropped puffer over a long tee, baggy jeans, and boots",
        "a mesh short over leggings with an oversized printed tee",
        "a varsity-free casual stack of hoodie, wide denim, and a cap",
        "loose proportions, visible graphics, and sneakers in a full-body look",
    ],
    "techwear": [
        "a full-body photo of a techwear outfit",
        "a styled outfit with a gorpcore aesthetic",
        "functional urban clothing with straps and technical fabric",
        "a waterproof shell layered for the city",
        "a black nylon jacket with buckles, straps, and cargo pockets",
        "a taped-seam shell, tapered technical pants, and trail shoes",
        "a utility vest with many pockets over a base layer and cargo pants",
        "a softshell jacket with a webbing belt and zippered thigh pockets",
        "a hooded windbreaker, convertible pants, and approach shoes",
        "matte black outerwear with seam lines and plastic hardware",
        "a modular jacket with dangling straps and a chest rig pocket",
        "a light hiking shell, cargo shorts over tights, and trail runners",
        "a dark anorak with a large hood and articulated knees",
        "a technical fleece under a shell and zip-off pants",
        "reflective piping on a black jacket with cargo trousers",
        "a storm flap jacket, glove-hook cuffs, and rugged sneakers",
        "multiple pockets, nylon cloth, and a cinched hem in a full-body look",
        "a gorp-style vest, long-sleeve base layer, and hiking pants",
        "a packable jacket worn open over a mock neck and cargo pants",
        "waterproof pants with a short shell and trail shoes",
        "a hooded coat with adjustable cords and a sling bag",
        "panelled nylon trousers and a half-zip technical top",
        "a city hiking look with a shell, beanie, and approach shoes",
        "black functional layers with visible buckles rather than tailoring",
    ],
    "grunge": [
        "a full-body photo of a grunge fashion outfit",
        "a styled outfit with a vintage grunge aesthetic",
        "worn, washed clothing with a loose careless fit",
        "distressed denim and a faded flannel in a full-body look",
        "an oversized plaid flannel over a faded tee and ripped jeans",
        "scuffed boots, a worn band tee, and baggy washed denim",
        "a frayed hem knit, acid-wash jeans, and beat-up sneakers",
        "an open flannel, a long thermal shirt, and destroyed denim",
        "sun-faded black jeans, a hole at the knee, and a loose gray tee",
        "a vintage washed denim jacket over a plaid shirt and boots",
        "pigment-dyed sweatshirt, scuffed canvas shoes, and loose jeans",
        "a slipped-off shoulder knit and ripped black skinny jeans",
        "checked flannel tied at the waist over a worn tank and jeans",
        "muddy-hem trousers, a faded hoodie, and leather boots",
        "a moth-eaten knit cardigan, graphic tee, and wide vintage jeans",
        "raw frayed shorts, tall socks, and old sneakers with a flannel",
        "double denim with heavy whiskering and a loose flannel",
        "a bleached tee, a plaid overshirt, and scuffed combat boots",
        "uneven faded wash, visible wear, and an untucked shirt",
        "a long plaid shirt as a jacket over a black tee and ripped jeans",
        "thrifted layers with clashing washes and worn shoes",
        "a destroyed knee jean, a chain wallet, and a faded hoodie",
        "soft worn corduroy and a stained-looking vintage tee",
        "careless layering of flannel, thermal, and distressed denim",
    ],
    "classic": [
        "a full-body photo of a classic fashion outfit",
        "a styled outfit with a preppy aesthetic",
        "tailored clothing with a tidy collar and neat proportions",
        "a polished collegiate look in navy and white",
        "a navy blazer, a button-down shirt, and pleated trousers",
        "an oxford shirt tucked into chinos with leather loafers",
        "a tailored wool jacket, a tie, and pressed trousers",
        "a cricket sweater over a collar and tailored shorts",
        "a cream tennis sweater, a polo, and pleated skirt or trousers",
        "a houndstooth blazer and a light blue shirt with chinos",
        "a trench coat over a shirt, tie, and straight wool trousers",
        "penny loafers, a belt, and a crisp tucked oxford",
        "a double-breasted blazer and pleated gray flannels",
        "a cable-knit vest, a collar, and tailored navy pants",
        "a white shirt with barrel cuffs and high-waist pleated trousers",
        "a camel coat over a suit-like shirt and trousers",
        "a polo shirt, a sweater on the shoulders, and chinos",
        "neat pleats, a structured shoulder, and polished leather shoes",
        "a tweed jacket, an oxford, and wool trousers",
        "a striped repp tie, a navy blazer, and gray trousers",
        "a shirtdress with a collar and a neat belt",
        "boat shoes with rolled chinos and a tucked polo",
        "a tailored coat, gloves, and a buttoned collar",
        "preppy layers of blazer, oxford, and pleats without graphics",
    ],
}


EXPANDED_QUERIES: dict[str, list[str]] = {
    "minimal": [
        "미니멀 패션 코디",
        "남자 미니멀룩 룩북",
        "여자 미니멀룩 코디",
        "놈코어 패션 코디",
        "모노톤 미니멀 코디",
        "minimalist fashion outfit full body",
        "normcore minimal street style lookbook",
        "scandinavian minimalist fashion outfit",
        "clean monochrome wool coat outfit",
        "quiet luxury minimal tailoring look",
    ],
    "street": [
        "스트리트 패션 코디",
        "스트릿 패션 룩북",
        "오버핏 후드 스트릿 코디",
        "여자 스트릿 패션 데일리룩",
        "남자 스트릿 코디 힙합",
        "korean streetwear outfit full body",
        "urban streetwear hoodie wide denim sneakers",
        "skatewear street fashion lookbook",
        "oversized graphic tee cargo street style",
        "tokyo harajuku casual streetwear outfit",
    ],
    "techwear": [
        "테크웨어 패션 코디",
        "고프코어 코디 룩북",
        "바람막이 카고팬츠 고프코어",
        "올블랙 테크웨어 코디",
        "아웃도어 고프코어 스트릿 패션",
        "techwear outfit full body black shell",
        "gorpcore hiking jacket cargo pants outfit",
        "acronym style techwear buckle straps",
        "waterproof hardshell trail runner outfit",
        "functional urban utility vest nylon cargo",
    ],
    "grunge": [
        "그런지 패션 코디",
        "빈티지 그런지 룩",
        "찢청 체크셔츠 그런지 코디",
        "락시크 빈티지 그런지 패션",
        "디스트로이드 데님 빈티지 코디",
        "grunge fashion outfit full body plaid",
        "90s vintage grunge distressed jeans boots",
        "ripped denim flannel oversized knit grunge",
        "fairy grunge worn vintage layering look",
        "alt grunge band tee combat boots outfit",
    ],
    "classic": [
        "클래식 패션 코디",
        "프레피룩 코디 룩북",
        "아이비리그 클래식 남친룩",
        "네이비 블레이저 치노팬츠 코디",
        "트위드 자켓 클래식 패션",
        "preppy classic fashion outfit blazer loafers",
        "ivy league menswear oxford chino tie",
        "old money classic tailoring trench outfit",
        "heritage wool tweed blazer pleated trousers",
        "collegiate cable knit sweater collar preppy",
    ],
}



def prompt_counts() -> dict[str, int]:
    return {mood: len(PROMPTS[mood]) for mood in MOODS}
