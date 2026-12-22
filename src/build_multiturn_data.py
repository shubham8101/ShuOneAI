"""
build_multiturn_data.py
Builds a multi-turn + single-turn SFT dataset (data/chat_data_mt.txt)
for ShuOneAI v2 memory training, importing existing single-turn pairs
from build_chat_data.py (zero duplication, zero deletion).

Format in file:
Each conversation is separated by a blank line ("\n\n"):
  user: ...
  shuone: ...
  user: ...
  shuone: ...

Masking rule (handled in train_chat_v2_mt.py):
- Loss trains on EVERY "shuone:" reply token (including its trailing '\n').
- ALL "user:" prompt turns and PAD tokens are masked with ignore_index = -100.
"""

import os
import random
from build_chat_data import build_pairs, VALID_CHARS, normalize

OUT_PATH = os.path.join("data", "chat_data_mt.txt")

# Multi-turn topic follow-ups (pronouns, ellipses, and natural back-and-forth).
# Each entry is a list of (user_msg, shuone_reply) turns.
MULTI_TURN_DIALOGUES = [
    # --- Railways follow-ups ---
    [
        ("what is wag9", "wag9 is a heavy duty electric freight locomotive on indian railways."),
        ("is it electric or diesel", "wag9 is an electric locomotive running on ac overhead wires."),
    ],
    [
        ("what is wag9", "wag9 is a heavy duty electric freight locomotive on indian railways."),
        ("what does g mean in it", "in wag9, g stands for goods freight service."),
    ],
    [
        ("what is wag9", "wag9 is a heavy duty electric freight locomotive on indian railways."),
        ("tell me more", "wag9 uses three phase ac traction motors built for heavy pulling power."),
    ],
    [
        ("what is wag9", "wag9 is a heavy duty electric freight locomotive on indian railways."),
        ("and wap7", "wap7 is a three phase ac electric passenger locomotive for express trains."),
    ],
    [
        ("what is wap7", "wap7 is a powerful electric passenger locomotive used by indian railways."),
        ("is it electric or diesel", "wap7 is an ac electric locomotive for broad gauge routes."),
    ],
    [
        ("what is wap7", "wap7 is a powerful electric passenger locomotive used by indian railways."),
        ("what does p mean in it", "in wap7, p stands for passenger service."),
    ],
    [
        ("what is wap7", "wap7 is a powerful electric passenger locomotive used by indian railways."),
        ("tell me more", "wap7 is a three phase ac workhorse hauling fast express trains across india."),
    ],
    [
        ("what is wap7", "wap7 is a powerful electric passenger locomotive used by indian railways."),
        ("and wag9", "wag9 is the heavy duty electric freight sibling built for goods trains."),
    ],
    [
        ("what is wap7", "wap7 is a powerful electric passenger locomotive used by indian railways."),
        ("what about wap5", "wap5 is another electric passenger loco tuned for high speed trains like shatabdi."),
    ],
    [
        ("what is wap5", "wap5 is a high speed electric passenger locomotive for premier express trains."),
        ("is it electric or diesel", "wap5 runs on broad gauge ac electric lines."),
    ],
    [
        ("what is wap5", "wap5 is a high speed electric passenger locomotive for premier express trains."),
        ("tell me more", "in wap5, w is broad gauge, a is ac electric, and p means passenger service."),
    ],
    [
        ("what is wdg4", "wdg4 is a powerful diesel electric freight locomotive in india."),
        ("is it electric or diesel", "wdg4 is a diesel electric locomotive built for goods freight."),
    ],
    [
        ("what is wdg4", "wdg4 is a powerful diesel electric freight locomotive in india."),
        ("what does d mean in it", "in wdg4, d stands for diesel traction on broad gauge tracks."),
    ],
    [
        ("what is wdg4", "wdg4 is a powerful diesel electric freight locomotive in india."),
        ("tell me more", "wdg4 is famous for its deep turbo sound while hauling heavy freight."),
    ],
    [
        ("what is wdg4", "wdg4 is a powerful diesel electric freight locomotive in india."),
        ("and wdp4", "wdp4 is the passenger sibling of wdg4, geared for faster express speeds."),
    ],
    [
        ("what is wdp4", "wdp4 is a high speed diesel electric passenger locomotive on indian railways."),
        ("is it electric or diesel", "wdp4 is a diesel electric locomotive for passenger trains."),
    ],
    [
        ("what is wdp4", "wdp4 is a high speed diesel electric passenger locomotive on indian railways."),
        ("tell me more", "in wdp4, w is broad gauge, d is diesel, and p means passenger service."),
    ],
    [
        ("what is wdp4", "wdp4 is a high speed diesel electric passenger locomotive on indian railways."),
        ("what about wdg4", "wdg4 is the goods freight version of that diesel loco family."),
    ],
    [
        ("what is wag9", "wag9 is a heavy duty electric freight locomotive on indian railways."),
        ("is it passenger or freight", "wag9 is built for freight goods trains, not passenger trains."),
        ("and wap7", "wap7 is built for passenger express trains."),
    ],
    [
        ("what is wap7", "wap7 is a powerful electric passenger locomotive used by indian railways."),
        ("is it passenger or freight", "wap7 is built for passenger express trains."),
        ("and wag9", "wag9 is built for heavy freight goods trains."),
    ],

    # --- ISRO & Space follow-ups ---
    [
        ("what is isro", "isro is india space research agency behind chandrayaan and mangalyaan."),
        ("which rocket does it use", "isro operates pslv, gslv, and the heavy lift lvm3 rocket."),
    ],
    [
        ("what is isro", "isro is india space research agency behind chandrayaan and mangalyaan."),
        ("tell me more", "isro builds satellites and cost effective space missions for india."),
    ],
    [
        ("what is lvm3", "lvm3 is isro heavy lift rocket used to launch chandrayaan missions."),
        ("what was its old name", "lvm3 was formerly called gslv mk3."),
    ],
    [
        ("what is lvm3", "lvm3 is isro heavy lift rocket used to launch chandrayaan missions."),
        ("tell me more", "lvm3 uses two solid boosters, a liquid core, and a cryogenic upper stage."),
    ],
    [
        ("what is chandrayaan", "chandrayaan is india lunar exploration program run by isro."),
        ("which rocket launched it", "chandrayaan 3 was launched by isro heavy lift lvm3 rocket."),
    ],
    [
        ("what is chandrayaan", "chandrayaan is india lunar exploration program run by isro."),
        ("tell me more", "chandrayaan 3 landed safely near the south pole of the moon."),
    ],
    [
        ("what is mangalyaan", "mangalyaan was india mars orbiter mission, reaching mars on its first try."),
        ("who launched it", "isro launched mangalyaan in 2013 to study mars."),
    ],
    [
        ("what is mangalyaan", "mangalyaan was india mars orbiter mission, reaching mars on its first try."),
        ("tell me more", "it studied the martian surface and made india the first asian nation in mars orbit."),
    ],

    # --- AI, PyTorch & ML follow-ups ---
    [
        ("what is ml", "machine learning lets algorithms learn patterns directly from data."),
        ("how is it different from dl", "deep learning is a part of ml that uses multi layer neural networks."),
    ],
    [
        ("what is ml", "machine learning lets algorithms learn patterns directly from data."),
        ("tell me more", "ml improves from examples instead of relying only on fixed rules."),
    ],
    [
        ("what is dl", "deep learning uses multi layer neural networks to learn complex patterns."),
        ("tell me more", "dl stacks layers of neurons to understand text, audio, or images."),
    ],
    [
        ("what is dl", "deep learning uses multi layer neural networks to learn complex patterns."),
        ("which library builds it", "pytorch is a popular python library for building deep learning models."),
    ],
    [
        ("what is pytorch", "pytorch is a deep learning library for building and training models on gpus."),
        ("which language uses it", "pytorch is mainly used with python."),
    ],
    [
        ("what is pytorch", "pytorch is a deep learning library for building and training models on gpus."),
        ("tell me more", "pytorch handles tensors, autograd, and neural network training with cuda."),
    ],
    [
        ("what is python", "python is a clean, readable programming language widely used for ai."),
        ("tell me more", "python powers deep learning libraries like pytorch and numpy."),
    ],
    [
        ("what is python", "python is a clean, readable programming language widely used for ai."),
        ("show hello world", "in python, you can write: print('hello world')"),
    ],
    [
        ("what is hello world", "hello world is a classic first program that prints a short greeting."),
        ("show me the code", "in python, you can write: print('hello world')"),
    ],
    [
        ("what is a transformer", "a transformer uses self attention to model context across a sequence."),
        ("tell me more", "it pairs attention blocks with feed forward layers and norms."),
    ],
    [
        ("what is a transformer", "a transformer uses self attention to model context across a sequence."),
        ("who uses it", "modern language models like gpt and shuone ai use transformers."),
    ],
    [
        ("what is bpe", "bpe merges frequent letter pairs into subwords so context goes much further."),
        ("why is it better", "compared to character level, bpe lets the same block size hold more words."),
    ],
    [
        ("what is overfitting", "overfitting is when a model memorizes training data and fails unseen text."),
        ("how do i fix it", "more diverse data, dropout, and weight decay help stop overfitting."),
    ],
    [
        ("what is temperature", "temperature controls sampling randomness. low is safe, high adds variety."),
        ("tell me more", "low temperature picks likely tokens; high temperature tries riskier choices."),
    ],
    [
        ("what is dropout", "dropout randomly turns off neurons during training to reduce memorizing."),
        ("is it used in chat", "no, dropout is active during training and turned off during eval and chat."),
    ],
    [
        ("what is git", "git is a version control tool that tracks code edits locally over time."),
        ("and github", "github hosts git repositories online for backup, sharing, and collaboration."),
    ],
    [
        ("what is a gpu", "a gpu runs thousands of matrix ops in parallel, making ai training fast."),
        ("which software runs pytorch on it", "cuda is nvidia software that lets pytorch run directly on gpus."),
    ],

    # --- Identity & Natural Conversation follow-ups ---
    [
        ("hi", "hi there! how can i help you today?"),
        ("how are you", "i am running smoothly on your gpu! how are you?"),
        ("i am good", "glad to hear that! what would you like to try next?"),
    ],
    [
        ("hi", "hello! i am shuone ai, built from scratch in india."),
        ("who made you", "shubham created and trained me from scratch on his laptop."),
        ("where is he from", "i was built in maharashtra, india using python and pytorch."),
    ],
    [
        ("who are you", "i am shuone ai, a small custom transformer built from scratch."),
        ("who made you", "i was built by shubham using python and pytorch."),
        ("why", "shubham created me to understand transformers and llms from scratch."),
    ],
    [
        ("who made you", "i was built by shubham using python and pytorch."),
        ("where are you from", "i was created in maharashtra, india."),
        ("thanks", "you are welcome! happy coding."),
    ],
    [
        ("tell me about yourself", "i am shuone ai, trained locally using python and pytorch."),
        ("how big are you", "my brain has only about 5.3 million params, so i only know short basics."),
    ],
    [
        ("can you do math", "i am a tiny text model, not a calculator, so i can easily mess up math."),
        ("what is 2 plus 2", "2 plus 2 is 4, though python is safer for bigger math."),
    ],
    [
        ("good morning", "good morning! hope you have a productive day."),
        ("i am fine", "nice! want to chat about ai, code, or railways?"),
    ],
    [
        ("thanks", "you are welcome! happy coding."),
        ("bye", "goodbye! keep training great models."),
    ],
    [
        ("what is wap7", "wap7 is a powerful electric passenger locomotive used by indian railways."),
        ("thanks", "you are welcome! ask me about another loco anytime."),
    ],
    [
        ("what is isro", "isro is india space research agency behind chandrayaan and mangalyaan."),
        ("thanks", "anytime! glad to share space basics."),
    ],
    [
        ("tell me a story", "i cannot tell good stories yet because my chat data only covers short basics."),
        ("ok", "cool! ask me about ai, python, isro, or trains instead."),
    ],
    [
        ("what is photosynthesis", "sorry, that topic is outside my training data right now."),
        ("why", "my dataset only covers ai, python, isro, and indian railways right now."),
    ],
    [
        ("what is cricket", "i do not know about that yet. my dataset only covers ai, python, isro, and trains."),
        ("ok what do you know", "i know short basics on ai, pytorch, python, isro, and indian trains."),
    ],
]

# Short-term user-fact recall examples (name & favorite topic memory).
# Diverse generic names help attention heads learn a copy pattern instead of memorizing 1 name.
NAMES = [
    "shubham", "rahul", "rohit", "amit", "priya", "neha", "arjun", "maya",
    "karthik", "anita", "manish", "sonal", "swati", "ananya", "siddharth", "tarun",
    "karan", "pooja", "sneha", "vikas", "nikhil", "rohan", "sahil", "tanvi",
    "aditya", "isha", "kabir", "meera", "raj", "diya", "varun", "yash",
    "ravi", "kunal", "pratik", "akash", "deepak", "sagar", "tushar", "nilesh",
    "gaurav", "harsh", "vivek", "sanket", "omkar", "vedant", "shreya", "rutuja",
    "sakshi", "dev", "nina", "sam", "alex", "leo", "max", "arya",
    "aisha", "zoya", "sohan", "rhea",
]

NAME_INTRO_TEMPLATES = [
    ("my name is {name}", "nice to meet you, {name}!"),
    ("i am {name}", "hello {name}! good to meet you."),
    ("call me {name}", "got it, {name}! how can i help you today?"),
]

NAME_RECALL_QUESTIONS = [
    "what is my name",
    "do you remember my name",
    "who am i",
]

# Optional filler turns placed between intro and recall so memory survives 1 extra turn.
FILLER_TURNS = [
    ("how are you", "i am running smoothly on your gpu! how are you?"),
    ("what is pytorch", "pytorch is a deep learning library for building and training models on gpus."),
    ("what is wag9", "wag9 is a heavy duty electric freight locomotive on indian railways."),
    ("what is isro", "isro is india space research agency behind chandrayaan and mangalyaan."),
    ("what is python", "python is a clean, readable programming language widely used for ai."),
]

FAV_TOPICS = [
    ("trains", "trains are awesome! ask me about wap7, wag9, or wdg4."),
    ("rockets", "rockets are cool! ask me about isro or lvm3."),
    ("python", "python is great for ai and pytorch."),
    ("ai", "ai is fun to build from scratch!"),
    ("pytorch", "pytorch makes training transformers on gpus simple."),
    ("space", "space science is amazing! isro does great missions."),
    ("music", "music is nice! sadly i cannot play songs in the terminal."),
    ("cars", "cars are cool, though my data focuses on ai, space, and trains."),
    ("coding", "coding is awesome! keep building step by step."),
    ("gaming", "gaming is fun! what are we testing today?"),
]

def format_convo(turns):
    lines = []
    for u, a in turns:
        nu = normalize(u)
        ca = " ".join(a.lower().split())
        lines.append(f"user: {nu}\nshuone: {ca}")
    return "\n".join(lines) + "\n"

def main():
    rng = random.Random(42)

    # 1. All existing single-turn pairs from build_chat_data.py
    single_pairs, skipped_single = build_pairs()
    conversations = [p for p in single_pairs]

    # 2. Topic follow-up multi-turn dialogues (repeat x3 so they aren't drowned out)
    mt_count = 0
    for dlg in MULTI_TURN_DIALOGUES:
        block = format_convo(dlg)
        if any(ch not in VALID_CHARS for ch in block):
            continue
        for _ in range(3):
            conversations.append(block)
            mt_count += 1

    # 3. Name memory dialogues (2-turn direct + 3-turn with filler)
    name_count = 0
    for name in NAMES:
        for _ in range(2):
            iu, ia = rng.choice(NAME_INTRO_TEMPLATES)
            rq = rng.choice(NAME_RECALL_QUESTIONS)
            block = format_convo([
                (iu.format(name=name), ia.format(name=name)),
                (rq, f"your name is {name}."),
            ])
            if not any(ch not in VALID_CHARS for ch in block):
                conversations.append(block)
                name_count += 1

        for _ in range(2):
            iu, ia = rng.choice(NAME_INTRO_TEMPLATES)
            fu, fa = rng.choice(FILLER_TURNS)
            rq = rng.choice(NAME_RECALL_QUESTIONS)
            block = format_convo([
                (iu.format(name=name), ia.format(name=name)),
                (fu, fa),
                (rq, f"your name is {name}."),
            ])
            if not any(ch not in VALID_CHARS for ch in block):
                conversations.append(block)
                name_count += 1

    # 4. Favorite topic memory dialogues (2-turn and 3-turn)
    fav_count = 0
    for topic, reply in FAV_TOPICS:
        for _ in range(2):
            block = format_convo([
                (f"i like {topic}", reply),
                ("what do i like", f"you told me that you like {topic}."),
            ])
            conversations.append(block)
            fav_count += 1
        fu, fa = rng.choice(FILLER_TURNS)
        block = format_convo([
            (f"my favorite topic is {topic}", reply),
            (fu, fa),
            ("what is my favorite topic", f"you said your favorite topic is {topic}."),
        ])
        conversations.append(block)
        fav_count += 1

    rng.shuffle(conversations)

    os.makedirs("data", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(conversations))

    total = len(conversations)
    max_chars = max(len(c) for c in conversations)
    print(f"Saved {total} conversations to {OUT_PATH}")
    print(f"  Single-turn (from build_chat_data.py): {len(single_pairs)} (skipped={skipped_single})")
    print(f"  Topic follow-up multi-turn (x3):       {mt_count} ({len(MULTI_TURN_DIALOGUES)} unique)")
    print(f"  Name recall multi-turn:                {name_count} ({len(NAMES)} names)")
    print(f"  Favorite-topic recall multi-turn:      {fav_count} ({len(FAV_TOPICS)} topics)")
    print(f"  Max conversation length:               {max_chars} chars")

if __name__ == "__main__":
    main()