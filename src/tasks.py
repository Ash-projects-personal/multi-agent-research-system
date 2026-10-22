"""The benchmark task set.

Each task is a research question with several parts, so answering it takes
more than one lookup: the system has to retrieve pages, pull the relevant
facts out of them, and combine them. Every task also carries the facts a
correct answer must contain. Each fact is a list of acceptable surface
forms; the scorer checks them mechanically against the final answer, so
the success criteria are fixed before any run and cannot be negotiated
afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Task:
    id: str
    question: str
    seed_queries: list[str]
    facts: list[list[str]]  # one inner list per required fact (alternates)


TASKS: list[Task] = [
    Task(
        id="apollo11",
        question="Who were the first two people to walk on the Moon, in what year did it happen, and what was the name of the lunar module that landed?",
        seed_queries=["Apollo 11 first Moon landing", "Apollo 11 lunar module Eagle"],
        facts=[["armstrong"], ["aldrin"], ["1969"], ["eagle"]],
    ),
    Task(
        id="curie",
        question="Marie Curie won Nobel Prizes in which two fields, and which two chemical elements are credited to her work?",
        seed_queries=["Marie Curie Nobel Prizes", "Marie Curie discovered elements polonium radium"],
        facts=[["physics"], ["chemistry"], ["polonium"], ["radium"]],
    ),
    Task(
        id="wright-brothers",
        question="In what year and at what location did the Wright brothers make the first powered airplane flight, and what was their airplane called?",
        seed_queries=["Wright brothers first flight Kitty Hawk", "Wright Flyer 1903"],
        facts=[["1903"], ["kitty hawk"], ["flyer"]],
    ),
    Task(
        id="penicillin",
        question="Who discovered penicillin, in what year, and what kind of organism produced it?",
        seed_queries=["discovery of penicillin Fleming 1928", "penicillin mould fungus discovery"],
        facts=[["fleming"], ["1928"], ["mould", "mold", "fungus", "penicillium"]],
    ),
    Task(
        id="dna-structure",
        question="Who published the double helix structure of DNA in 1953, in which journal did it appear, and whose X-ray diffraction work provided key evidence?",
        seed_queries=["Watson Crick double helix 1953 Nature", "Rosalind Franklin DNA X-ray Photo 51"],
        facts=[["watson"], ["crick"], ["nature"], ["franklin"]],
    ),
    Task(
        id="everest",
        question="Who first reached the summit of Mount Everest and in what year, and how high is the mountain according to the most recent official survey?",
        seed_queries=["first ascent Mount Everest Hillary Norgay 1953", "Mount Everest height 2020 survey"],
        facts=[["hillary"], ["norgay", "tenzing"], ["1953"], ["8,848", "8848", "8,849", "8849"]],
    ),
    Task(
        id="gutenberg",
        question="Who is credited with developing the movable type printing press in Europe, around what year, and in which city did he work?",
        seed_queries=["Gutenberg printing press Mainz", "movable type printing press 1440"],
        facts=[["gutenberg"], ["1440", "1439", "1440s", "1450"], ["mainz"]],
    ),
    Task(
        id="jenner-vaccination",
        question="Who carried out the first vaccination, in what year, and which two diseases were involved in the experiment?",
        seed_queries=["Edward Jenner first vaccination 1796", "Jenner cowpox smallpox vaccine"],
        facts=[["jenner"], ["1796"], ["cowpox"], ["smallpox"]],
    ),
    Task(
        id="einstein-1905",
        question="In what year did Albert Einstein publish the special theory of relativity, what is the famous equation associated with it, and in which city was he living and working at the time?",
        seed_queries=["Einstein special relativity 1905 Bern", "annus mirabilis papers E mc2"],
        facts=[["1905"], ["e=mc", "e = mc"], ["bern"]],
    ),
    Task(
        id="titanic",
        question="In what year did the Titanic sink, in which ocean, and which two ports was it travelling between?",
        seed_queries=["Titanic sinking 1912 Southampton New York", "Titanic North Atlantic iceberg"],
        facts=[["1912"], ["atlantic"], ["southampton"], ["new york"]],
    ),
    Task(
        id="world-wide-web",
        question="Who invented the World Wide Web, at which research institution was he working, and in what year did he propose it?",
        seed_queries=["Tim Berners-Lee invented World Wide Web CERN", "World Wide Web proposal 1989"],
        facts=[["berners"], ["cern"], ["1989"]],
    ),
    Task(
        id="human-genome",
        question="In what year was the Human Genome Project declared complete, which private company raced the public project to the finish, and roughly how many protein-coding genes does the human genome contain?",
        seed_queries=["Human Genome Project completed 2003", "Celera Genomics human genome race"],
        facts=[["2003"], ["celera"], ["20,000", "20000", "19,900", "19900", "20,500", "20500"]],
    ),
    Task(
        id="photosynthesis",
        question="Which pigment in plants captures light for photosynthesis, which gas is taken in from the air, and which gas is released?",
        seed_queries=["photosynthesis chlorophyll carbon dioxide oxygen", "how photosynthesis works pigment"],
        facts=[["chlorophyll"], ["carbon dioxide"], ["oxygen"]],
    ),
    Task(
        id="ww1-trigger",
        question="Which assassination triggered the outbreak of the First World War, in what year did it happen, and in which city?",
        seed_queries=["assassination Franz Ferdinand Sarajevo 1914", "cause of First World War assassination"],
        facts=[["franz ferdinand"], ["1914"], ["sarajevo"]],
    ),
    Task(
        id="moon-orbit",
        question="What is the Moon's average distance from Earth, and how long does the Moon take to complete one orbit around Earth?",
        seed_queries=["Moon average distance from Earth 384400 km", "Moon orbital period 27.3 days"],
        facts=[["384,400", "384400", "384,000", "384000"], ["27.3", "27 days", "27.32"]],
    ),
    Task(
        id="eniac",
        question="ENIAC was one of the first general purpose electronic computers. In what year was it completed, at which university was it built, and who were its two main designers?",
        seed_queries=["ENIAC completed 1945 University of Pennsylvania", "ENIAC designers Mauchly Eckert"],
        facts=[["1945", "1946"], ["pennsylvania"], ["mauchly"], ["eckert"]],
    ),
    Task(
        id="amazon-river",
        question="Which river carries more water than any other river on Earth, into which ocean does it empty, and roughly how long is it?",
        seed_queries=["Amazon River largest discharge Atlantic Ocean", "Amazon River length kilometres"],
        facts=[["amazon"], ["atlantic"], ["6,400", "6400", "6,992", "6992", "6,575", "6575", "6,800", "6800", "7,000", "7000"]],
    ),
    Task(
        id="darwin",
        question="Who wrote On the Origin of Species, in what year was it published, and what is the central mechanism of evolution it proposes?",
        seed_queries=["Darwin On the Origin of Species 1859", "natural selection theory of evolution"],
        facts=[["darwin"], ["1859"], ["natural selection"]],
    ),
]
