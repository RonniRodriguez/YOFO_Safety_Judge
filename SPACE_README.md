---
title: YOFO Safety Evaluator
emoji: 🛡️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.0.0
app_file: app.py
pinned: false
license: mit
short_description: Fast & Cheap LLM Safety Judging with YOFO method
---

# YOFO Safety Evaluator 🛡️

This Space demonstrates the **YOFO (You Only Forward Once)** method for evaluating chatbot safety.

Instead of calling a judge model 12 separate times to check for violence, hate speech, etc., YOFO embeds all requirements into a single prompt template and extracts all 12 judgments in a **single forward pass**.

## 🚀 Performance

- **Speed**: ~4x faster than standard baselines
- **Cost**: ~10x cheaper (10x fewer tokens)
- **Granularity**: Checks 12 specific safety dimensions

## 📚 How it works

1. The user prompt and model response are formatted into a special template.
2. We append 12 questions (Violence?, Hate Speech?, etc.).
3. The model runs ONCE.
4. We read the logits at the specific token positions for each question to get YES/NO probabilities instantly.

Based on the paper: *You Only Forward Once: Efficient Safety Evaluation*

