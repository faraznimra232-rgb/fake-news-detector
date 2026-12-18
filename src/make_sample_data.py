"""Create a SMALL SYNTHETIC dataset so the whole project runs end to end in seconds.

!!! DEMO ONLY !!!  The articles are template-generated and invented. A model trained on
them only learns the templates' style and proves nothing about real fake news.
Use a real dataset (see README) for anything you report or present.

    python -m src.make_sample_data
"""
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_DIR, RANDOM_SEED  # noqa: E402

ORGS = ["The city council", "The health ministry", "The national bank", "The transport authority",
        "The university", "The election commission", "The energy regulator", "The water board"]
PLACES = ["Riverton", "Northvale", "Eastbridge", "Lakemont", "Southfield", "Hillcrest"]
TOPICS = ["a new bus network", "a hospital expansion", "a school meals programme",
          "interest rate changes", "a flood defence project", "a public library renovation",
          "a solar power plant", "road repairs"]

REAL_OPEN = ["{org} said on {day} that it will approve {topic} in {place}, according to a statement.",
             "{org} announced {topic} for {place} on {day}, officials said.",
             "A report released on {day} by {org} outlined {topic} in {place}."]
REAL_BODY = ["Officials said the plan follows a review completed earlier this year.",
             "The proposal will be debated at a public meeting next month.",
             "A spokesperson said the cost would be covered by the existing budget.",
             "Independent analysts noted that the effects would take several years to measure.",
             "Residents may submit comments until the end of the consultation period.",
             "The statement did not give a final date for the start of work.",
             "Opposition members asked for more detail about the schedule and funding."]

FAKE_OPEN = ["SHOCKING: The truth about {topic} in {place} that THEY don't want you to see!!!",
             "BREAKING!!! {org} caught hiding {topic} - you won't believe what insiders reveal!",
             "EXPOSED: secret plan behind {topic} in {place} - the mainstream media is silent!"]
FAKE_BODY = ["Wake up people, this is the biggest cover-up of our lifetime.",
             "An anonymous source close to the elites confirmed everything we suspected.",
             "Share this before it gets deleted, they are already trying to silence us!",
             "The so-called experts are lying to you and the proof is right here.",
             "Nobody is talking about this, but the evidence is impossible to ignore.",
             "They want you to stay asleep while they destroy everything you love.",
             "Doctors hate this, politicians fear this, and the media banned this story."]


def make_article(rng: random.Random, fake: bool) -> dict:
    ctx = dict(org=rng.choice(ORGS), place=rng.choice(PLACES), topic=rng.choice(TOPICS),
               day=rng.choice(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]))
    opens, bodies = (FAKE_OPEN, FAKE_BODY) if fake else (REAL_OPEN, REAL_BODY)
    headline = rng.choice(opens).format(**ctx)
    body = [rng.choice(opens).format(**ctx)] + rng.sample(bodies, k=rng.randint(4, 6))
    return {"title": headline, "text": " ".join(body), "label": int(fake)}


def main(n_per_class: int = 300) -> Path:
    rng = random.Random(RANDOM_SEED)
    rows = [make_article(rng, fake) for fake in (False, True) for _ in range(n_per_class)]
    df = pd.DataFrame(rows).sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    out = DATA_DIR / "processed" / "sample_demo.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} SYNTHETIC demo rows to {out}")
    return out


if __name__ == "__main__":
    main()
