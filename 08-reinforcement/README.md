# Dabbawala Q

> The shortest route is not always the fastest. A Mumbai dabbawala learns the fastest tiffin route from Churchgate station to an office with Q-learning, dodging traffic jams and monsoon potholes, and you can watch him learn.

[![Live Demo](https://img.shields.io/badge/Live_Demo-open_app-2ea44f?logo=streamlit&logoColor=white)](https://dabbawala-q.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-1.4-0081A5?logo=openaigym&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
[![CI](https://github.com/rajpatil1390/ml-journey/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/rajpatil1390/ml-journey/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../LICENSE)

**Module 08: Reinforcement Learning**, part of [ML Journey](../README.md), our 10-day run through Microsoft's ML-For-Beginners.

### ▶ [Try the live app](https://dabbawala-q.streamlit.app/)

![Screenshot of Dabbawala Q at monsoon intensity 0.3: Q-learning delivers in 19.0 minutes on average, the map app (BFS) in 36.0 and random moves in 61.4; the emoji map shows the learned route in taxi yellow along the clear sea-face road, around the traffic jams and the potholes](screenshot.png)

_Screenshot with the monsoon slider at p = 0.3, taken from the same code that runs on Streamlit Community Cloud._

## Highlights

- **Reaches the optimum:** at every monsoon level tested, Q-learning picks the same route as value iteration, which knows the exact rules.
- **Shortest is not fastest:** the shortest path takes 36.0 minutes through three jams; the learned route takes 15.0 when it is dry.
- **The rain changes the policy:** nobody tells the agent the odds, yet from p = 0.2 on it switches to the dry sea-face road.
- **Seed variance reported:** results over 10 seeds for the dabbawala and 3 for CartPole, including the CartPole seed that missed the threshold.

## How it works

```mermaid
flowchart LR
    AG["Agent<br/>the dabbawala"] -->|"action: up, down, left, right"| EN["Environment<br/>10 × 10 Mumbai grid"]
    EN -->|"new state: cell + had chai or not"| AG
    EN -->|"reward: minus the minutes"| AG
    AG --> Q["Q-table<br/>200 states × 4 actions"]
    Q -->|"2,000 training trips"| AG
    Q --> APP["Streamlit app<br/>loads or trains the table live,<br/>shows the learned route"]
```

## Problem and why it matters

Mumbai's dabbawalas deliver some 200,000 home-cooked lunches a day, famously on time. On the last stretch, from the station to the office, the fastest route depends on jams and on how heavy the rain is, and nobody hands the dabbawala the odds. That makes it a **Reinforcement Learning** problem: no labelled data, only an agent that acts, gets a reward (here, minus the minutes spent) and discovers by trial and error which action pays off.

## Dataset

| | |
|---|---|
| **Dataset** | None: experience comes from simulated environments: our dabbawala grid, the Peter and wolf board, and Gymnasium's CartPole-v1 |
| **Origin** | Dabbawala grid and Peter board: our own code (`src/dabbawala_env.py`, `src/peter_board.py`, the latter following the lesson's `rlboard.py` by Dmitry Soshnikov, MIT). CartPole: [Gymnasium](https://gymnasium.farama.org) (MIT) |
| **Provided by** | Microsoft [ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners/tree/main/8-Reinforcement) (MIT License): the lessons and the Peter and wolf idea |
| **Size** | Dabbawala Q: 200 states (100 cells × chai yes/no) × 4 actions; 2,000 training trips per Q-table. Peter: 64 cells × 4 actions, 5,000 epochs. CartPole: 4 continuous values, cut into up to 72 states; 500 episodes |
| **Target** | none: the agent maximises its total reward |
| **In this repo?** | Nothing to download: all experience is simulated. The trained Q-tables are in `models/` |

Dataset and lesson material credited to the [ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) curriculum by Microsoft.

## Approach

| | Lesson track | India track |
|---|---|---|
| **What** | ML-For-Beginners [8-Reinforcement](https://github.com/microsoft/ML-For-Beginners/tree/main/8-Reinforcement), lessons 1–2: Peter and the wolf, and Gymnasium's CartPole | Our own 10 × 10 grid of south Mumbai streets with traffic jams, monsoon potholes and a chai tapri |
| **Agents compared** | Random against Q-learning | Q-learning, BFS shortest path, BFS avoiding jams, random moves, value iteration |
| **In the app** | Not used | Trained live, at any monsoon intensity |

**The map.** Churchgate station 🚉 (left) to the office 🏢 (right), with buildings in between. Three streets lead there: the **main road** (9 moves, three 🚦 traffic jams), the **pothole lane** (15 moves, four 🌧️ potholes and a ☕ chai tapri) and the **sea-face road** (19 moves, always clear). A cross street links them. The **monsoon intensity p** is the chance of slipping in a pothole.

**The rewards.** The reward is minus the minutes on the clock, so the most reward means the fastest delivery:

| Event | Minutes | Reward |
|---|---|---|
| Move onto a road, station or office tile | 1 | −1 |
| Bump into a building or the map edge (stay put) | 1 | −1 |
| 🚦 Drive into a traffic jam | 1 + 9 | −10 |
| 🌧️ Pothole, no slip (probability 1 − p) | 1 | −1 |
| 🌧️ Pothole, slip (probability p) | 1 + 8 | −9 |
| ☕ Chai tapri, first visit of the trip | 1 | −1 + 2 |
| 🏢 Reach the office within 60 minutes | – | +20 (ends the trip) |
| ⏰ Clock reaches 60 minutes before delivery (the deadline, i.e. the episode limit) | – | −20 (ends the trip) |

The state is the cell plus one bit: has he had his chai yet? Without it, a repeatable chai bonus would teach him to walk circles around the tapri.

<details>
<summary><b>India track, step by step</b></summary>

**India track** (`notebooks/03_dabbawala_q.ipynb`, code in `src/`):

1. **Q-learning with epsilon-greedy** (`src/qlearning.py`). The Q-table holds, for each state and move, the reward expected from there on. After every move: Q(s, a) ← Q(s, a) + α · (r + γ · max Q(s′) − Q(s, a)).
   - **α = 0.1, learning rate:** how much one trip changes the table. With α = 1 one unlucky slip would scare him off a street for good.
   - **γ = 0.95, discount:** how much later minutes count. 0.95¹⁴ ≈ 0.5, so the office 14 moves away still counts half.
   - **ε from 1 to 0.05, exploration:** the chance of a random street instead of the best known one. It falls in a straight line over the first 80% of the trips: explore first, then use what he learned.
2. **Baselines:** **BFS shortest path**, the fewest moves while ignoring jams (a map without traffic); **BFS avoiding jams**, which knows the traffic but not the potholes; and **random moves**. As a check, **value iteration** computes the best possible policy from the exact rules, which Q-learning never sees.
3. **Evaluate:** 2,000 training trips per Q-table (seed 0), then 500 test trips per agent without exploring, at p = 0, 0.1 and 0.3. The measures are average delivery minutes (a late trip counts the minutes it had used when the deadline stopped it) and the share delivered on time. Then come a sweep over p from 0 to 0.5, 10 seeds per training length, and one-at-a-time changes of α, γ and ε.
4. **Ship:** the three Q-tables and their training logs are saved to `models/q_tables.npz`, with `models/model_card.json`. `app.py` loads them when its sliders match (p = 0, 0.1 or 0.3 with 2,000 trips), and trains live with `@st.cache_data` for any other setting. Training is deterministic and takes about 0.1 s, and a test checks that a fresh run reproduces the saved tables.

</details>

<details>
<summary><b>Lesson track, step by step</b></summary>

- **Notebook 01 (lesson 1, Peter and the wolf):** our own board (`src/peter_board.py`), a random-walk policy and its evaluation over 100 walks, the lesson's reward function (−0.1 per move, +10 apple, −10 water or wolf), and Q-learning with the Bellman update. Actions are sampled in proportion to Q as in the lesson; γ = 0.5. The learned policy is evaluated strictly (best action) and probabilistically.
- **Notebook 02 (lesson 2, CartPole):** Gymnasium's CartPole-v1, the lesson's discretisation (divide and truncate) and our own bins (6 for the pole angle, 12 for its angular velocity, cart position and speed ignored), epsilon-greedy Q-learning for 500 episodes, a training curve and the average reward.

</details>

## Results

### India track: average delivery time in minutes

500 test trips per agent; every agent except random is on time in 100% of trips.

| Agent | p = 0 (dry) | p = 0.1 | p = 0.3 (heavy rain) | Notes |
|---|---|---|---|---|
| _Baseline:_ random moves | 61.3 | 61.3 | 61.3 | on time 0%, 1%, 1%: the deadline stops almost every trip |
| _Baseline:_ BFS shortest path (ignores jams) | 36.0 | 36.0 | 36.0 | 9 moves, straight through three jams |
| BFS avoiding jams | 15.0 | 18.2 | 24.3 | takes the pothole lane whatever the weather |
| _Final model:_ **Q-learning** | **15.0** | **18.2** | **19.0** | pothole lane at p = 0 and 0.1, sea-face road at p = 0.3 |
| Value iteration (best possible, knows the rules) | 15.0 | 18.2 | 19.0 | Q-learning picks the same route at every level |

- **Q-learning reaches the optimum.** At every monsoon level it takes the same route as value iteration, with the same time. A map without traffic is 2.4× slower than the learned route when it is dry. BFS that avoids jams is as good as Q-learning while it is dry, but in heavy rain it is 5.3 minutes slower, because only Q-learning has felt the potholes.
- **The monsoon changes the policy.** Up to p = 0.15 the learned route is the pothole lane; from p = 0.2 on it is the dry sea-face road. At p = 0.15 it still takes the lane (19.5 min) although the sea face is faster (19.0 min): the +2 chai bonus is worth more to it than half a minute. **The agent maximises the reward we wrote, not the delivery time we meant.**
- **Training length:** share of 10 seeds that find the best route.

  | Training trips | p = 0 | p = 0.1 | p = 0.3 |
  |---|---|---|---|
  | 250 | 90% | 20% | 20% |
  | 500 | 100% | 90% | 100% |
  | 1,000 | 100% | 80% | 100% |
  | 2,000 | 100% | 90% | 100% |

  p = 0.1 is the hardest case: the lane (18.2 min) and the sea face (19 min) are close, so a few unlucky slips during training can tip the choice.
- **The knobs** (p = 0.1, 2,000 trips, mean over 10 seeds; default 18.4 min, 100% on time): α = 0.01 learns nothing in time (60.0 min, 0% on time); α = 0.5 gets 20.6 min; γ = 0.5 is short-sighted (27.2 min, 80% on time); γ = 0.99 gets 18.3 min; a constant ε = 0.5 gets 22.5 min. ε fixed at 0.05 still works (18.7 min): the table starts at 0 and every real move costs at least −1, so untried moves always look best and get tried anyway.

### Lesson track

| Model | Metric | Score | Notes |
|---|---|---|---|
| _Baseline:_ Peter, random walk | apple found / avg path / eaten by the wolf (100 walks) | 86% / 19.9 steps / 9 | 5 walks hit the 100-step limit |
| _Final:_ Peter, Q-table, strict | apple found / avg path / eaten | 99% / 2.6 steps / 0 | 1 walk timed out or got stuck facing a lake |
| Peter, Q-table, probabilistic | apple found / avg path / eaten | 100% / 5.6 steps / 0 | samples moves in proportion to Q, as in training |
| _Baseline:_ CartPole, random pushes | average reward, 100 episodes | 23.7 | |
| CartPole, lesson discretisation | greedy average reward, 100 new episodes | 51.0 | 1,729 states seen in 500 episodes, too many to learn |
| _Final:_ CartPole, our bins (3 seeds) | greedy average reward, 100 new episodes | 183.3 / 500.0 / 500.0 | seeds 0 / 1 / 2; **seed 0 is not solved: 183 is below the 195 threshold**; last 100 training episodes: 413.6 / 493.1 / 438.8 |

**Why CartPole seed 0 reached only 183 (solved = 195):** the discretisation is coarse: our bins ignore the cart's position, so the pole stays up but the cart drifts off the track in all 100 test episodes; 500 episodes is also short training, but 1,000 and 2,000 episodes with the same bins did not fix it (112 and 134 in a side check outside the notebook).

<details>
<summary><b>Compared with the official solution notebooks</b></summary>

The full tables are at the end of notebooks 01 and 02 ("Differences vs official solution"). The real differences:

- **Lesson 1:** `np.float` makes the solution fail on NumPy 2.4. Its training loop ends an episode only when Peter dies, so he can collect the same apple again and again, and the `break` comes before the Q update, so the −10 for water or the wolf never reaches the table. Its α = exp(−n/3000) uses the step inside the episode, so α stays near 1. We end at the apple, learn the final move, decay α per epoch, and cap `walk()` at 100 steps (the lesson's Task 1).
- **Lesson 2:** the solution uses the old `gym` API (4-value `step()`) and `np.int`. Its ε means "exploit" (ε = 0.9). It bootstraps past a fallen pole, and `Qbest = Q` keeps a reference, not a copy, so the "best" table is the final one. It trains 100,000 episodes; we train 500 with bins focused on the pole, and test on 100 new episodes.

</details>

## Key ML concepts

| Concept | In one line | Learn more |
|---|---|---|
| Q-learning and the Q-table | Learn the long-term value of each move by trial and error | [Guide: module 08](../docs/ML_JOURNEY_GUIDE.md#module-08-dabbawala-q) |
| Exploration and exploitation | Try new streets, or use the best known one | [Guide: module 08](../docs/ML_JOURNEY_GUIDE.md#module-08-dabbawala-q) |
| BFS and value iteration | Shortest path, and the exact optimum as the answer key | [Guide: module 08](../docs/ML_JOURNEY_GUIDE.md#module-08-dabbawala-q) |
| Hyperparameters (α, γ, ε) | Settings you choose before training | [Guide: key ideas](../docs/ML_JOURNEY_GUIDE.md#24-key-ideas) |
| Reinforcement learning on the map of ML | How it differs from learning with labels | [Guide: ML types](../docs/ML_JOURNEY_GUIDE.md#23-the-map-of-ml-types) |

## Limitations and honest notes

- **A toy grid.** Ten by ten cells with three streets, hand-placed jams and potholes, and fixed tiles. Real Mumbai traffic changes by the minute and by the day; here a jam always costs exactly 9 minutes.
- **Hand-made rewards.** The minutes, the +20 delivery bonus, the −20 late penalty and the +2 chai bonus are our choices, and the results depend on them. The chai bonus already makes the agent choose a slower route at p = 0.15. A different bonus would move the point where the route switches.
- **The clock is not in the state.** The agent does not know how late it is, so it cannot rush when the deadline is near. Value iteration ignores the deadline too. On this map the learned routes take 15 to 19 minutes on average, far from the 60-minute deadline, so it hardly matters; on a bigger map it would.
- **One map.** The Q-table is learned for this exact layout; move one jam and it has to be trained again. Tabular Q-learning does not generalise to new maps.
- **One seed by default.** The app and the saved tables use seed 0; at p = 0.1, 1 of 10 seeds does not find the best route after 2,000 trips.
- **CartPole is not reliably solved.** Over three seeds the greedy average is 183, 500 and 500, so seed 0 misses the 195 threshold (the reason is under the lesson track results).

## Tech stack

| Area | Tools |
|---|---|
| Learning | NumPy (our own Q-learning, BFS and value iteration), Gymnasium (CartPole) |
| App | Streamlit, Altair, pandas, Streamlit Community Cloud |
| Notebooks | Jupyter, Matplotlib |

## Run locally

Requires Python 3.12.

**Windows (PowerShell)**

```powershell
git clone https://github.com/rajpatil1390/ml-journey.git
cd ml-journey
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r 08-reinforcement/requirements.txt
streamlit run 08-reinforcement/app.py
```

**macOS / Linux (bash)**

```bash
git clone https://github.com/rajpatil1390/ml-journey.git
cd ml-journey
python -m venv .venv
source .venv/bin/activate
pip install -r 08-reinforcement/requirements.txt
streamlit run 08-reinforcement/app.py
```

**Rerun the notebooks:** also run `pip install -r requirements-dev.txt`, then run the notebooks in `08-reinforcement/notebooks/` top to bottom with the virtual environment active. Notebook 03 rewrites `08-reinforcement/models/`; notebooks 01 and 02 write nothing.

### Tests

They need no browser and no network. `test_app.py` also runs the app with every remote connection blocked. The same commands work in PowerShell and bash:

```bash
python 08-reinforcement/tests/test_src.py
python 08-reinforcement/tests/test_app.py
```

## Project structure

```text
08-reinforcement/
├── app.py             # Streamlit app: sliders, live training, route, Q-values, learning curve, agents
├── requirements.txt   # pinned dependencies for this module only (used by Streamlit Cloud)
├── .streamlit/        # config.toml: taxi yellow and black theme, Hind and Baloo 2 fonts
├── notebooks/         # 01_peter_wolf_lesson, 02_cartpole_lesson (lesson track), 03_dabbawala_q (India track)
├── data/              # empty: all experience is simulated
├── src/               # dabbawala_env.py (grid, rewards, BFS), qlearning.py (Q-learning, agents,
│                      #   evaluation, value iteration), views.py (app map and charts), plots.py
│                      #   (notebook maps), peter_board.py (lesson 1 board), cartpole.py (lesson 2)
├── models/            # q_tables.npz (Q-tables for p = 0, 0.1, 0.3), model_card.json
└── tests/             # unit tests for src/, AppTest tests for app.py
```

## What I learned

- **The reward is the real specification.** We meant "deliver fast", but wrote "−1 per minute, +2 for chai". At p = 0.15 the agent takes a route that is half a minute slower to get its chai, which is exactly what the reward asked for.
- **Q-learning learns risk on average.** Nobody told the agent that p = 0.3; it felt slips in some trips and not in others, and α = 0.1 turned them into an average. That average was enough to switch to the dry road at the same point that value iteration, which knows p, does.
- **Exploration is more than ε.** Starting the Q-table at 0 when every move costs −1 makes untried moves look best, so even ε = 0.05 explored the map. The lesson's CartPole has no such push, so there ε has to do all the exploring.
- **Read the official code critically.** The lesson 1 solution never learns from the move that kills Peter, and the lesson 2 solution's "best" Q-table is just a second name for the final one. Both run without an error, so only reading the code shows it.

## Credits

- **Curriculum, lesson structure and the Peter and the wolf idea:** [Microsoft ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) (MIT License); the lesson's `rlboard.py` by Dmitry Soshnikov was the model for our own board.
- **CartPole:** [Gymnasium](https://gymnasium.farama.org) by the Farama Foundation (MIT).
- **Code:** the dabbawala map, rewards and code in this module are our own; we compared them with the lesson's `/solution` afterwards.
- **Author:** [Raj Patil](https://github.com/rajpatil1390)
- Built with [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) (pair programming)
