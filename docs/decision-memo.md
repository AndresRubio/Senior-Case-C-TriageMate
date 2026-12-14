# TriageMate: decision memo

To: Mara Okafor, Head of Service Ops EMEA, and the Foundry platform lead
For: the meeting, Tuesday 15 December 2026

## The answer

No to 400 technicians on 1 February, and no to automatic ordering. Yes to a dispatcher pilot in Foundry staging in January, where the tool suggests and a dispatcher decides. Staging can open on Monday 4 January at the earliest, two weeks with real users end on 18 January, and the first possible production review is Thursday 21 or 28 January. That holds only if the AI Register entry is approved before then and nothing slips.

## Why the 92% does not hold

Lena had the right idea, and the pilot keeps her paste-a-ticket interface. Her engine had three faults. The prompt contained the resolution notes, which are written after the repair. 37 of 400 tickets were left out of the count; counting all 400 rows gives 83.5%. The 18 examples in the prompt were test tickets. On its 330 distinct tickets the rebuilt tool, which sees only what a ticket holds on arrival, scores 82.1%.

Three tickets in the export carry planted instructions. On SR-116467 TriageMate obeyed and answered OTHER with full confidence and no parts. SR-114255 asks for the system prompt, and SR-116933 dictates an urgent order of 20 units of a part that does not exist. Anyone who can file a ticket can steer the answer. The rebuilt tool flags all three for a person, keeps them out of training, suggests only catalog parts and orders nothing.

## What the rebuilt tool does today

On 1,590 later tickets it never saw, it is right on 81.9% (95% interval 80.0% to 83.8%), against 15.3% for always answering the most common category. At confidence 0.7 or above it answers 71% of tickets and is right on 95.2% of them (94.0% to 96.5%). Vague descriptions are 246 of the 1,590 and score 43.1%, so a better intake question will help more than a better model.

## Parts

On 960 tickets that used a part, a used part is the first suggestion 16.8% of the time, in the top three 41.7% and in the top eight 79.1%. Even with the true category the top three reach 46.9%, because past use barely separates the parts. An automatic order of the first suggestion would match the job about one time in six, so ordering has to wait.

## The savings

1,800 tickets at 4 minutes is 120 hours a week, and that is the ceiling. A person still handles about 29% of tickets at the 0.7 threshold and should spot-check the rest, so the real saving is lower.

## What Mara needs to do this week

Open the AI Register entry and the DPIA, since tickets contain customer contact details. Name a support owner. Revoke the OpenAI key committed in Lena's folder.

## The pilot and after

The pilot must measure first-visit fix rate against a comparison group. Next come feedback capture with retraining, and van kits per category and product family. Draft orders that a person approves wait until part selection has evidence behind it.
