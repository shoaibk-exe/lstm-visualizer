"""
LSTM Next-Word Predictor — Step-by-Step Visual Walkthrough
Mirrors the exact pipeline from lstm.ipynb:
  raw text -> tokenizer -> input sequences -> padding -> X/y split
  -> one-hot y -> Embedding+LSTM+Dense model -> training -> generation
"""

import streamlit as st
import numpy as np
import pandas as pd
import time

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.callbacks import Callback

st.set_page_config(page_title="LSTM Step-by-Step", page_icon="🧠", layout="wide")

# ----------------------------------------------------------------------------
# THE EXACT TRAINING DATA FROM YOUR NOTEBOOK
# ----------------------------------------------------------------------------
DEFAULT_DATA = """ The history of technology is closely connected with the history of human civilization. From the earliest stone tools to modern artificial intelligence systems, people have continuously developed new methods to solve problems and improve their quality of life. Every generation builds upon the knowledge accumulated by previous generations, creating a cycle of innovation that drives society forward.

Knowledge is one of the most valuable resources available to humanity. Unlike physical resources, knowledge can be shared without being depleted. When one person teaches another person a new skill, both individuals retain access to that knowledge. This unique property allows ideas to spread rapidly and contribute to scientific, cultural, and economic progress.

Education plays a fundamental role in personal development and societal advancement. Schools, universities, libraries, and online learning platforms provide opportunities for people to acquire new skills and expand their understanding of the world. Continuous learning has become increasingly important as technology evolves and industries adapt to changing conditions.

The scientific method provides a structured approach for investigating questions and testing hypotheses. Scientists begin by observing phenomena, formulating explanations, conducting experiments, and analyzing results. Through repeated testing and peer review, scientific knowledge becomes more reliable and accurate over time.

Computers have revolutionized the way information is processed and communicated. Early computers occupied entire rooms and performed relatively simple calculations compared to modern devices. Today, smartphones contain more computing power than many historical supercomputers and are used by billions of people worldwide.

Software development involves designing, implementing, testing, and maintaining computer programs. Developers use programming languages to express instructions that computers can execute. Different programming languages offer different strengths and are chosen based on project requirements, performance considerations, and developer preferences.

Python has become one of the most popular programming languages due to its readability, versatility, and extensive ecosystem of libraries. It is commonly used for web development, automation, data analysis, machine learning, scientific computing, and artificial intelligence applications.

Data is often described as the new oil because of its importance in modern economies. Organizations collect data from numerous sources, including websites, sensors, transactions, and social media platforms. Analyzing this information helps businesses make informed decisions and identify opportunities for improvement.

Machine learning enables computers to learn patterns from data rather than relying solely on explicitly programmed rules. By training models on historical examples, machine learning systems can make predictions, classify information, and automate complex tasks. Applications range from recommendation systems to fraud detection and medical diagnosis.

Artificial neural networks are inspired by the structure of biological brains. Although simplified compared to actual neurons, artificial neural networks can learn complex relationships within data. Deep neural networks contain many layers that progressively extract higher-level representations from raw inputs.

Recurrent neural networks were developed to handle sequential information. Unlike traditional feedforward networks, recurrent networks maintain internal states that can carry information from previous inputs. This capability makes them suitable for processing text, speech, and time-series data.

Long Short-Term Memory networks improve upon traditional recurrent neural networks by introducing memory cells and gating mechanisms. These features help address problems related to vanishing gradients and allow the network to retain relevant information over longer sequences. As a result, LSTMs became widely used in language modeling and sequence prediction tasks.

Natural language processing focuses on enabling computers to understand and generate human language. Challenges in NLP include ambiguity, context, grammar, semantics, and cultural variations. Advances in deep learning have significantly improved the performance of NLP systems across many tasks.

Language models learn statistical relationships between words and phrases. During training, they analyze large collections of text and identify patterns that help predict future words in a sequence. This ability forms the basis of many modern conversational AI systems.

Computer vision enables machines to interpret visual information from images and videos. Tasks in computer vision include image classification, object detection, semantic segmentation, pose estimation, and optical character recognition. Deep learning has dramatically improved performance in these areas.

Autonomous vehicles rely on a combination of sensors, machine learning algorithms, mapping systems, and control mechanisms. These vehicles must continuously perceive their environment, predict potential hazards, and make safe driving decisions in real time.

Cloud computing provides scalable access to computing resources over the internet. Organizations can rent storage, processing power, and networking infrastructure without investing heavily in physical hardware. Cloud services support applications ranging from small websites to global enterprise systems.

Cybersecurity focuses on protecting information systems from unauthorized access, disruption, and misuse. Security professionals use encryption, authentication mechanisms, monitoring tools, and incident response strategies to safeguard digital assets.

The internet has transformed communication by enabling people to exchange information instantly across vast distances. Email, messaging applications, video conferencing platforms, and social media networks connect individuals and organizations around the world.

Databases are essential components of modern software systems. They store structured information and provide efficient methods for retrieving, updating, and managing data. Relational databases organize information into tables, while NoSQL databases offer flexible approaches for handling diverse data types.

Algorithms are step-by-step procedures used to solve problems or perform computations. Efficient algorithms can dramatically reduce the time and resources required to process information. Computer scientists study algorithm design and analysis to develop more effective solutions.

Robotics combines mechanical engineering, electronics, computer science, and artificial intelligence. Robots are used in manufacturing, healthcare, agriculture, logistics, exploration, and research. Advances in machine learning continue to expand robotic capabilities.

Environmental sustainability has become an important global priority. Scientists, policymakers, businesses, and communities work together to address challenges such as climate change, resource depletion, pollution, and biodiversity loss. Technological innovation plays a significant role in developing sustainable solutions.

Healthcare technology has improved diagnostic accuracy, treatment effectiveness, and patient outcomes. Medical imaging systems, wearable devices, electronic health records, and AI-assisted diagnostic tools support healthcare professionals in delivering better care.

Space exploration expands humanity's understanding of the universe. Satellites, telescopes, space probes, and crewed missions collect valuable scientific data and inspire future generations. Continued exploration may lead to new discoveries about planets, stars, galaxies, and the origins of life.

Economic systems influence how resources are allocated within societies. Markets, governments, institutions, and individuals interact in complex ways to produce goods and services. Understanding economic principles helps policymakers and businesses make informed decisions.

Innovation often emerges from collaboration between people with diverse backgrounds and expertise. Interdisciplinary teams combine knowledge from different fields to solve complex problems and develop creative solutions. Effective communication and teamwork are essential components of successful innovation.

Critical thinking involves evaluating information objectively and making reasoned judgments. Individuals who practice critical thinking examine evidence, consider alternative perspectives, identify assumptions, and draw conclusions based on logical analysis.

Problem-solving is a fundamental skill applicable across many domains. Effective problem solvers define objectives clearly, gather relevant information, generate potential solutions, evaluate trade-offs, and implement appropriate actions. Experience and practice improve problem-solving abilities over time.

The future of technology remains uncertain, but continued advances in artificial intelligence, biotechnology, renewable energy, quantum computing, and materials science are likely to shape the coming decades. Understanding these developments helps individuals and organizations prepare for emerging opportunities and challenges. """

# ----------------------------------------------------------------------------
# SESSION STATE
# ----------------------------------------------------------------------------
defaults = {
    "data": DEFAULT_DATA,
    "tokenizer": None,
    "input_sequences": None,
    "ml": None,
    "padded": None,
    "X": None,
    "y_raw": None,
    "y": None,
    "model": None,
    "history": None,
    "trained": False,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

st.title("🧠 LSTM Next-Word Predictor")
st.caption("A step-by-step visual walkthrough of your notebook's full pipeline — from raw text to a trained model that writes the next word.")

steps = [
    "1. Raw Text",
    "2. Tokenizer",
    "3. Input Sequences",
    "4. Padding",
    "5. X / y Split",
    "6. One-Hot Encode y",
    "7. Build Model",
    "8. Train Model",
    "9. Generate Text",
]
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs(steps)

# ============================================================================
# STEP 1 — RAW TEXT
# ============================================================================
with tab1:
    st.header("Step 1 — The raw `data` string")
    st.markdown(
        "This is the exact multi-paragraph string from your notebook's first cell. "
        "It's stored in one Python variable called `data`."
    )
    st.code('data = """ ... """', language="python")

    data = st.text_area("You can edit the training text here if you want to experiment:",
                         value=st.session_state["data"], height=200)
    st.session_state["data"] = data

    paragraphs = [p for p in data.split("\n") if p.strip()]
    c1, c2, c3 = st.columns(3)
    c1.metric("Total characters", len(data))
    c2.metric("Total words (whitespace split)", len(data.split()))
    c3.metric("Paragraphs (lines)", len(paragraphs))

    with st.expander("Show the first paragraph as it sits in the variable"):
        st.write(paragraphs[0] if paragraphs else "(empty)")

# ============================================================================
# STEP 2 — TOKENIZER
# ============================================================================
with tab2:
    st.header("Step 2 — Fit the `Tokenizer`")
    st.code(
        "tokenizer = Tokenizer()\n"
        "tokenizer.fit_on_texts([data])",
        language="python",
    )
    st.markdown(
        "Keras's `Tokenizer` scans every word in `data`, lowercases it, strips punctuation, "
        "and assigns each **unique word** an integer ID — most frequent word gets the lowest ID. "
        "This mapping is stored in `tokenizer.word_index`."
    )

    if st.button("▶ Run Step 2: fit_on_texts", type="primary"):
        tokenizer = Tokenizer()
        tokenizer.fit_on_texts([st.session_state["data"]])
        st.session_state["tokenizer"] = tokenizer
        st.success(f"Tokenizer fit! Vocabulary size = {len(tokenizer.word_index)} unique words "
                    f"(+1 reserved for padding index 0 = {len(tokenizer.word_index)+1} total).")

    if st.session_state["tokenizer"] is not None:
        tok = st.session_state["tokenizer"]
        vocab_df = pd.DataFrame(
            sorted(tok.word_index.items(), key=lambda x: x[1]),
            columns=["word", "index"],
        )
        c1, c2 = st.columns([1, 1])
        with c1:
            st.metric("Vocabulary size (len(tokenizer.word_index))", len(tok.word_index))
            st.markdown("**`tokenizer.word_index`** (word → integer id), first 30 entries:")
            st.dataframe(vocab_df.head(30), use_container_width=True, height=300)
        with c2:
            st.markdown("**Most frequent words get the lowest index.** Try it live:")
            sample_word = st.text_input("Type a word from the text to look up its index:", value="the")
            sw = sample_word.lower().strip()
            if sw in tok.word_index:
                st.success(f"`tokenizer.word_index['{sw}']` → **{tok.word_index[sw]}**")
            else:
                st.warning(f"'{sw}' is not in the vocabulary.")

# ============================================================================
# STEP 3 — INPUT SEQUENCES
# ============================================================================
with tab3:
    st.header("Step 3 — Build `input_sequences` (n-gram chunks)")
    st.code(
        "input_sequences = []\n"
        "for sentence in data.split('\\n'):\n"
        "    tokenized_sequence = tokenizer.texts_to_sequences([sentence])[0]\n"
        "    for i in range(1, len(tokenized_sequence)):\n"
        "        input_sequences.append(tokenized_sequence[:i+1])",
        language="python",
    )
    st.markdown(
        "For every line, the sentence is converted to a list of integer IDs. Then **every growing "
        "prefix** of that line (length 2, 3, 4, ... up to the full line) is saved as a training example. "
        "This is how the model learns *'given these words, what comes next?'* for every possible prefix length."
    )

    if st.session_state["tokenizer"] is None:
        st.info("Run Step 2 first to fit the tokenizer.")
    else:
        if st.button("▶ Run Step 3: build input_sequences", type="primary"):
            tokenizer = st.session_state["tokenizer"]
            input_sequences = []
            for sentence in st.session_state["data"].split("\n"):
                tokenized_sequence = tokenizer.texts_to_sequences([sentence])[0]
                for i in range(1, len(tokenized_sequence)):
                    input_sequences.append(tokenized_sequence[:i + 1])
            st.session_state["input_sequences"] = input_sequences
            st.success(f"Built {len(input_sequences)} training sequences (n-gram prefixes).")

        if st.session_state["input_sequences"] is not None:
            seqs = st.session_state["input_sequences"]
            tok = st.session_state["tokenizer"]
            st.metric("Total input_sequences", len(seqs))

            st.markdown("**Live example — first line of text turning into prefixes:**")
            first_line = [p for p in st.session_state["data"].split("\n") if p.strip()][0]
            tokenized_first = tok.texts_to_sequences([first_line])[0]
            words_first = first_line.split()

            demo_rows = []
            for i in range(1, min(8, len(tokenized_first))):
                prefix_ids = tokenized_first[:i + 1]
                prefix_words = [w for w, idx in tok.word_index.items() if idx in prefix_ids]
                words_in_order = []
                id_to_word = {v: k for k, v in tok.word_index.items()}
                words_in_order = [id_to_word.get(t, "?") for t in prefix_ids]
                demo_rows.append({
                    "prefix length": i + 1,
                    "token ids": prefix_ids,
                    "words (input + target)": " ".join(words_in_order[:-1]) + "  →  [" + words_in_order[-1] + "]",
                })
            st.dataframe(pd.DataFrame(demo_rows), use_container_width=True)
            st.caption("Each row = one training example. The bracketed last word is what the model must predict given the words before it.")

            with st.expander("Show raw input_sequences (first 20)"):
                st.write(seqs[:20])

# ============================================================================
# STEP 4 — PADDING
# ============================================================================
with tab4:
    st.header("Step 4 — Pad all sequences to equal length")
    st.code(
        "ml = max(len(x) for x in input_sequences)\n"
        "padded_input_sequences = pad_sequences(input_sequences, maxlen=ml, padding='pre')",
        language="python",
    )
    st.markdown(
        "Sequences have different lengths (some prefixes are short, some are long). Neural networks "
        "need fixed-size input, so every sequence is **left-padded with zeros** (`padding='pre'`) up to "
        "`ml`, the length of the longest sequence."
    )

    if st.session_state["input_sequences"] is None:
        st.info("Run Step 3 first.")
    else:
        if st.button("▶ Run Step 4: pad_sequences", type="primary"):
            seqs = st.session_state["input_sequences"]
            ml = max(len(x) for x in seqs)
            padded = pad_sequences(seqs, maxlen=ml, padding="pre")
            st.session_state["ml"] = ml
            st.session_state["padded"] = padded
            st.success(f"Padded! Longest sequence length (ml) = {ml}. Shape = {padded.shape}")

        if st.session_state["padded"] is not None:
            padded = st.session_state["padded"]
            c1, c2, c3 = st.columns(3)
            c1.metric("ml (max length)", st.session_state["ml"])
            c2.metric("padded_input_sequences.shape[0] (rows)", padded.shape[0])
            c3.metric("padded_input_sequences.shape[1] (cols)", padded.shape[1])

            st.markdown("**Before → after padding, for the same examples shown in Step 3:**")
            seqs = st.session_state["input_sequences"]
            n_show = min(6, len(seqs))
            rows = []
            for i in range(n_show):
                rows.append({
                    "original (variable length)": seqs[i],
                    "padded (length = ml)": list(padded[i]),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
            st.caption("Zeros are added to the **left** so every row has exactly `ml` columns.")

# ============================================================================
# STEP 5 — X / y SPLIT
# ============================================================================
with tab5:
    st.header("Step 5 — Split into `X` (input) and `y` (target)")
    st.code(
        "X = padded_input_sequences[:, :-1]\n"
        "y = padded_input_sequences[:, -1]",
        language="python",
    )
    st.markdown(
        "For every padded row, the **last column is the answer** (the word to predict). "
        "Everything before it is the input context the LSTM will read."
    )

    if st.session_state["padded"] is None:
        st.info("Run Step 4 first.")
    else:
        if st.button("▶ Run Step 5: split X and y", type="primary"):
            padded = st.session_state["padded"]
            X = padded[:, :-1]
            y_raw = padded[:, -1]
            st.session_state["X"] = X
            st.session_state["y_raw"] = y_raw
            st.success(f"X.shape = {X.shape}   |   y.shape = {y_raw.shape}")

        if st.session_state["X"] is not None:
            X, y_raw = st.session_state["X"], st.session_state["y_raw"]
            c1, c2 = st.columns(2)
            c1.metric("X.shape (samples, ml-1)", str(X.shape))
            c2.metric("y.shape (samples,)", str(y_raw.shape))

            n_show = min(6, X.shape[0])
            tok = st.session_state["tokenizer"]
            id_to_word = {v: k for k, v in tok.word_index.items()}
            id_to_word[0] = "<pad>"
            rows = []
            for i in range(n_show):
                input_words = " ".join(id_to_word.get(t, "?") for t in X[i])
                target_word = id_to_word.get(y_raw[i], "?")
                rows.append({"X[i] (input ids)": list(X[i]), "y[i] (target id)": y_raw[i],
                              "decoded": f"\"{input_words.strip()}\"  →  predict \"{target_word}\""})
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

# ============================================================================
# STEP 6 — ONE-HOT y
# ============================================================================
with tab6:
    st.header("Step 6 — One-hot encode `y`")
    st.code(
        "from tensorflow.keras.utils import to_categorical\n"
        "y = to_categorical(y, num_classes=len(tokenizer.word_index)+1)",
        language="python",
    )
    st.markdown(
        "The model's final layer is a softmax over the whole vocabulary, so each target word-id "
        "needs to become a **one-hot vector** of length `vocab_size` (1 at the correct word's index, "
        "0 everywhere else). This is what `categorical_crossentropy` loss expects."
    )

    if st.session_state["y_raw"] is None:
        st.info("Run Step 5 first.")
    else:
        if st.button("▶ Run Step 6: to_categorical", type="primary"):
            tok = st.session_state["tokenizer"]
            y_raw = st.session_state["y_raw"]
            num_classes = len(tok.word_index) + 1
            y = to_categorical(y_raw, num_classes=num_classes)
            st.session_state["y"] = y
            st.success(f"y.shape = {y.shape}  (samples × vocab_size). Memory: {y.nbytes/1e6:.1f} MB")

        if st.session_state["y"] is not None:
            y = st.session_state["y"]
            y_raw = st.session_state["y_raw"]
            c1, c2 = st.columns(2)
            c1.metric("y.shape (samples, vocab_size)", str(y.shape))
            c2.metric("Total floats stored", f"{y.size:,}")

            st.markdown("**One example, fully expanded:**")
            idx = st.slider("Pick a training example index to inspect", 0, y.shape[0] - 1, 0)
            tok = st.session_state["tokenizer"]
            id_to_word = {v: k for k, v in tok.word_index.items()}
            id_to_word[0] = "<pad>"
            target_id = int(y_raw[idx])
            st.write(f"`y_raw[{idx}]` = **{target_id}**  (word: **{id_to_word.get(target_id,'?')}**)")
            vec = y[idx]
            nonzero = np.nonzero(vec)[0]
            st.write(f"`to_categorical` output is a vector of length {len(vec)}. "
                     f"Only index **{nonzero[0]}** is 1.0 — every other entry is 0.0.")
            show_n = min(40, len(vec))
            chunk_df = pd.DataFrame({"index": range(show_n), "value": vec[:show_n]})
            st.bar_chart(chunk_df.set_index("index"), height=200)
            st.caption(f"Showing first {show_n} entries of the one-hot vector (full length = {len(vec)}).")

# ============================================================================
# STEP 7 — BUILD MODEL
# ============================================================================
with tab7:
    st.header("Step 7 — Build the model: `Embedding → LSTM → Dense`")
    st.code(
        "model = Sequential()\n"
        "model.add(Embedding(len(tokenizer.word_index)+1, 100, input_length=ml-1))\n"
        "model.add(LSTM(150))\n"
        "model.add(Dense(len(tokenizer.word_index)+1, activation='softmax'))\n"
        "model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])",
        language="python",
    )
    st.markdown("""
- **Embedding layer**: turns each integer word-id into a learned 100-dimensional dense vector. Input length = `ml-1` (the X width from Step 5).
- **LSTM(150)**: reads the sequence of embeddings one timestep at a time, keeping a 150-unit hidden/cell state that carries context forward. Outputs a single 150-dim vector summarizing the whole input sequence.
- **Dense(vocab_size, softmax)**: converts that summary into a probability distribution over every word in the vocabulary — the predicted next word.
""")

    if st.session_state["tokenizer"] is None or st.session_state["ml"] is None:
        st.info("Run Steps 2 and 4 first (need tokenizer + ml).")
    else:
        if st.button("▶ Run Step 7: build & compile model", type="primary"):
            tok = st.session_state["tokenizer"]
            ml = st.session_state["ml"]
            vocab_size = len(tok.word_index) + 1

            model = Sequential()
            model.add(Embedding(vocab_size, 100, input_length=ml - 1))
            model.add(LSTM(150))
            model.add(Dense(vocab_size, activation="softmax"))
            model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
            # Force-build the model so layer.count_params() / summary() work
            # before any training has happened (newer Keras builds lazily on first call).
            model.build(input_shape=(None, ml - 1))
            st.session_state["model"] = model
            st.success("Model built and compiled!")

        if st.session_state["model"] is not None:
            model = st.session_state["model"]
            st.markdown("**`model.summary()`**")
            summary_lines = []
            model.summary(print_fn=lambda x: summary_lines.append(x))
            st.code("\n".join(summary_lines), language="text")

            layer_rows = []
            for layer in model.layers:
                try:
                    out_shape = layer.output.shape
                except Exception:
                    out_shape = "?"
                try:
                    param_count = layer.count_params()
                except Exception:
                    param_count = "?"
                layer_rows.append({
                    "layer": layer.name,
                    "type": layer.__class__.__name__,
                    "output shape": str(out_shape),
                    "param count": param_count,
                })
            st.dataframe(pd.DataFrame(layer_rows), use_container_width=True)
            try:
                st.metric("Total trainable parameters", f"{model.count_params():,}")
            except Exception:
                st.caption("Parameter count will display once the model has been built.")

# ============================================================================
# STEP 8 — TRAIN MODEL
# ============================================================================
with tab8:
    st.header("Step 8 — Train: `model.fit(X, y, epochs=100)`")
    st.markdown(
        "Training runs forward passes + backprop over the whole dataset for the chosen number of "
        "epochs, watching loss (categorical crossentropy) go down and accuracy go up."
    )

    if st.session_state["model"] is None or st.session_state["y"] is None:
        st.info("Run Steps 5–7 first (need X, y, and a compiled model).")
    else:
        epochs = st.slider("Epochs (notebook used 100 — reduce here for a faster demo)", 5, 100, 30, step=5)
        c1, c2 = st.columns(2)
        with c1:
            run = st.button("▶ Run Step 8: model.fit(X, y, epochs=%d)" % epochs, type="primary")
        with c2:
            if st.session_state["trained"]:
                st.success("Model already trained in this session.")

        if run:
            X = st.session_state["X"]
            y = st.session_state["y"]

            progress_bar = st.progress(0, text="Starting training...")
            chart_placeholder = st.empty()
            metric_cols = st.columns(2)
            loss_metric = metric_cols[0].empty()
            acc_metric = metric_cols[1].empty()

            history_data = {"epoch": [], "loss": [], "accuracy": []}

            class StreamlitCallback(Callback):
                def on_epoch_end(self, epoch, logs=None):
                    logs = logs or {}
                    history_data["epoch"].append(epoch + 1)
                    history_data["loss"].append(logs.get("loss"))
                    history_data["accuracy"].append(logs.get("accuracy"))
                    progress_bar.progress((epoch + 1) / epochs,
                                           text=f"Epoch {epoch+1}/{epochs} — loss: {logs.get('loss'):.4f}, accuracy: {logs.get('accuracy'):.4f}")
                    loss_metric.metric("Current loss", f"{logs.get('loss'):.4f}")
                    acc_metric.metric("Current accuracy", f"{logs.get('accuracy'):.2%}")
                    df = pd.DataFrame(history_data).set_index("epoch")
                    chart_placeholder.line_chart(df)

            model = st.session_state["model"]
            model.fit(X, y, epochs=epochs, verbose=0, callbacks=[StreamlitCallback()])

            st.session_state["history"] = history_data
            st.session_state["trained"] = True
            st.success(f"Training complete! Final loss: {history_data['loss'][-1]:.4f}, "
                       f"final accuracy: {history_data['accuracy'][-1]:.2%}")

        if st.session_state["history"] is not None and not run:
            df = pd.DataFrame(st.session_state["history"]).set_index("epoch")
            st.line_chart(df)

# ============================================================================
# STEP 9 — GENERATE TEXT
# ============================================================================
with tab9:
    st.header("Step 9 — Generate text word-by-word")
    st.code(
        'text = "fundamental"\n'
        "for i in range(5):\n"
        "    tokentext = tokenizer.texts_to_sequences([text])[0]\n"
        "    padded = pad_sequences([tokentext], maxlen=ml, padding='pre')\n"
        "    pred = model.predict(padded, verbose=0)\n"
        "    pos = np.argmax(pred, axis=-1)[0]\n"
        "    for word, index in tokenizer.word_index.items():\n"
        "        if index == pos:\n"
        "            text += \" \" + word\n"
        "            break",
        language="python",
    )
    st.markdown(
        "This is **autoregressive generation**: each loop, the current text is tokenized + padded, "
        "fed through the trained model, and the highest-probability next word (`argmax`) is appended. "
        "That longer text becomes the input for the next loop."
    )

    if not st.session_state["trained"]:
        st.info("Train the model in Step 8 first to generate meaningful predictions.")
    else:
        c1, c2 = st.columns([2, 1])
        with c1:
            seed_text = st.text_input("Seed text (`text` variable)", value="fundamental")
        with c2:
            n_words = st.number_input("Words to generate", min_value=1, max_value=20, value=5)

        if st.button("▶ Run Step 9: generate", type="primary"):
            model = st.session_state["model"]
            tokenizer = st.session_state["tokenizer"]
            ml = st.session_state["ml"]
            id_to_word = {v: k for k, v in tokenizer.word_index.items()}

            text = seed_text
            steps_log = []
            placeholder = st.empty()

            for i in range(int(n_words)):
                tokentext = tokenizer.texts_to_sequences([text])[0]
                padded = pad_sequences([tokentext], maxlen=ml, padding="pre")
                pred = model.predict(padded, verbose=0)
                pos = int(np.argmax(pred, axis=-1)[0])
                confidence = float(np.max(pred))

                next_word = "?"
                for word, index in tokenizer.word_index.items():
                    if index == pos:
                        next_word = word
                        break

                top5_idx = np.argsort(pred[0])[-5:][::-1]
                top5 = [(id_to_word.get(int(j), "<pad>"), float(pred[0][j])) for j in top5_idx]

                steps_log.append({
                    "step": i + 1,
                    "text so far (before)": text,
                    "predicted next word": next_word,
                    "confidence": f"{confidence:.2%}",
                    "top-5 candidates": ", ".join(f"{w} ({p:.1%})" for w, p in top5),
                })

                text += " " + next_word
                placeholder.markdown(f"### Building: _{text}_")
                time.sleep(0.15)

            st.success(f"Final generated text: **{text}**")
            st.markdown("**Step-by-step trace:**")
            st.dataframe(pd.DataFrame(steps_log), use_container_width=True)

st.divider()
st.caption("Built to visually trace every variable in your lstm.ipynb pipeline — run with: `conda activate dw && streamlit run app.py`")