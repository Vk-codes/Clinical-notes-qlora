"""Hand-written drug list, used (a) to fill `medications` when a note has no
medication section and (b) to flag drugs in an output that the conversation
never mentions. It is not complete: a drug missing from here is not detected."""
import re

DRUG_NAMES = """
acetaminophen tylenol ibuprofen motrin advil aleve naproxen meloxicam mobic celebrex diclofenac voltaren
aspirin tramadol ultram oxycodone percocet hydrocodone norco vicodin morphine codeine lortab
gabapentin neurontin lyrica pregabalin flexeril cyclobenzaprine robaxin methocarbamol baclofen
lisinopril losartan valsartan amlodipine norvasc metoprolol toprol lopressor carvedilol coreg atenolol
hydrochlorothiazide lasix furosemide torsemide bumex spironolactone aldactone digoxin hydralazine clonidine
entresto cardizem diltiazem amiodarone eliquis xarelto warfarin coumadin plavix clopidogrel heparin lovenox
atorvastatin lipitor simvastatin crestor rosuvastatin pravastatin zetia
metformin glipizide insulin lantus novolog humalog januvia jardiance farxiga ozempic trulicity
levothyroxine synthroid unithroid cytomel methimazole
omeprazole prilosec protonix pantoprazole nexium pepcid famotidine zantac ranitidine miralax zofran reglan
prozac fluoxetine zoloft sertraline lexapro escitalopram celexa citalopram cymbalta duloxetine effexor
venlafaxine wellbutrin bupropion trazodone xanax ativan lorazepam klonopin clonazepam valium buspirone
adderall ritalin abilify seroquel lamictal lithium topamax keppra sumatriptan imitrex amitriptyline
albuterol flovent advair symbicort spiriva singulair combivent prednisone medrol methylprednisolone
dexamethasone decadron hydrocortisone cortisone kenalog triamcinolone clobetasol fluticasone flonase
claritin zyrtec allegra benadryl sudafed robitussin mucinex nasacort
amoxicillin augmentin azithromycin zithromax z-pak doxycycline clindamycin cephalexin keflex cipro
ciprofloxacin levaquin bactrim penicillin vancomycin nitrofurantoin macrobid flagyl metronidazole rocephin
ceftriaxone acyclovir valtrex paxlovid remdesivir
allopurinol colchicine probenecid methotrexate plaquenil hydroxychloroquine humira enbrel folic
tamoxifen letrozole anastrozole arimidex carboplatin cisplatin paclitaxel etoposide
flomax tamsulosin finasteride cialis viagra testosterone estrogen progesterone oxybutynin clomid
tretinoin epiduo benzoyl narcan suboxone fosamax synvisc epinephrine epipen
""".split()

DRUG_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, DRUG_NAMES), key=len, reverse=True)) + r")\b", re.I)
_FREQ = (r"(?: (?:by mouth|daily|nightly|weekly|as needed|once|twice|a day|a week|per day|every \d+ hours"
         r"|(?:\d|two|three|four) times|at night|at bedtime))*")
# drug, then optionally a dose close after it ("lisinopril to 40 mg daily")
MENTION_RE = re.compile(DRUG_RE.pattern + r"(?: (?:to|at|of|from))?(?: (\d[\d.,]* ?(?:mg|mcg|units|milligrams?|grams?)\b" + _FREQ + "))?", re.I)
NEGATED_RE = re.compile(r"\b(den(?:y|ies|ied)|never|allerg\w*|avoid\w*|not (?:taken|taking|tried)|no longer|without)\b", re.I)


def find_drugs(text):
    """Drug names in the text, lower case. Also matches spoken plurals ("two advils")."""
    return {m.lower() for m in re.findall(DRUG_RE.pattern.removesuffix(r"\b") + r"s?\b", text, re.I)}


def extract_medications(note_text):
    """'drug dose frequency' strings from free text. One entry per drug; the last
    mention that has a dose wins, because the plan comes at the end of a note."""
    found = {}
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", note_text):
        if NEGATED_RE.search(sentence):
            continue
        for m in MENTION_RE.finditer(sentence):
            name, dose = m.group(1), m.group(2)
            if name.lower() not in found or dose:
                found[name.lower()] = f"{name} {dose}" if dose else name
    return "; ".join(found.values())
