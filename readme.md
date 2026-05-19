# AI Commentator v3.0
(readme editted by chatgpt)

A local-first AI commentary pipeline that listens to your microphone, watches your screen, understands what is happening through a vision-language model, and responds through a character-driven AI voice.

This project started as an AI game commentator, but the long-term goal is much bigger: a local AI system that can become a game companion, voice assistant, coding assistant, file editor, web researcher, and eventually a universal AI character that can learn games with you like a friend sitting next to you.

---

## What This Project Does

AI Commentator v3.0 connects several local AI tools into one real-time pipeline.

At a high level, it can:

* Listen to your microphone.
* Convert your speech into text.
* Detect when you are talking to the AI character.
* Capture your screen.
* Send screenshots to a local vision-language model.
* Ask a local text-generation model to respond in character.
* Speak the response back through text-to-speech.
* Load different game profiles.
* Load different character personalities.

The basic flow looks like this:

```text
Your voice
  → Vosk speech-to-text
  → Intent detection
  → Decision engine
  → Optional screen understanding through Ollama VLM
  → Local LLM response through KoboldCPP
  → Text-to-speech output
```

The screen flow looks like this:

```text
Game screen
  → Screen capture
  → Image resize/compression
  → Ollama vision-language model
  → Visual state summary
  → Commentary context
```

This means the project is not just a chatbot. It is a small local orchestration system that connects audio, vision, language, profiles, characters, and TTS together.

---

## Current Status

This project is experimental but functional.

It has been tested with:

* Windows
* Vosk offline speech recognition
* Ollama running Qwen2.5-VL
* KoboldCPP running a local GGUF text model
* Windows TTS fallback
* A generic profile
* A League of Legends profile
* SillyTavern-style character cards

The current system can already talk in character, answer questions, look at the screen when asked, and run during gameplay.

It is not finished or polished yet. Expect setup work, configuration, and occasional debugging.

---

## Who This README Is For

This README is written for someone who has downloaded the project and has no idea what to install or how the pieces fit together.

You do not need to understand the whole codebase before running it. You do need to install the external tools it depends on.

The most important thing to understand is this:

**AI Commentator does not include the AI models themselves.**

You must provide:

* A speech model for Vosk.
* A vision model through Ollama.
* A text-generation model through KoboldCPP.
* Optional character cards.

The Python code is the pipeline that connects everything.

---

## Required External Software

You need these installed before the pipeline can work.

---

## 1. Python

Recommended version:

```text
Python 3.11.x
```

Python 3.11 is recommended because many audio and scientific packages are more stable on it than on the newest Python versions.

Download Python from:

```text
https://www.python.org/downloads/
```

During installation, make sure to check:

```text
Add Python to PATH
```

To verify Python is installed, open Command Prompt or PowerShell and run:

```bat
python --version
```

You should see something like:

```text
Python 3.11.x
```

If Windows opens the Microsoft Store instead, Python is not installed correctly or is not on PATH.

---

## 2. Git

Git is used to download and manage the project.

Download Git from:

```text
https://git-scm.com/downloads
```

After installing, verify it works:

```bat
git --version
```

---

## 3. Ollama

Ollama runs the local vision-language model.

The vision-language model is what allows the AI to look at your screen.

Download Ollama from:

```text
https://ollama.com/
```

After installing, verify it works:

```bat
ollama --version
```

The project expects Ollama to be running at:

```text
http://localhost:11434
```

The default OpenAI-compatible endpoint used by this project is:

```text
http://localhost:11434/v1/chat/completions
```

### Recommended Vision Model

A tested option is:

```bat
ollama pull qwen2.5vl:7b
```

You may use another vision-language model if your hardware requires something smaller or faster.

### Recommended Ollama Launch Script

If you have an NVIDIA GPU, it is best to force Ollama to use that GPU and prevent it from choosing the wrong device or creating a huge context.

Create a file called:

```text
start_ollama_vlm_gpu.bat
```

Example:

```bat
@echo off

taskkill /IM ollama.exe /F >nul 2>&1

set CUDA_VISIBLE_DEVICES=GPU-YOUR-GPU-UUID-HERE
set OLLAMA_CONTEXT_LENGTH=4096
set OLLAMA_NUM_PARALLEL=1
set OLLAMA_MAX_LOADED_MODELS=1

ollama serve
```

To find your NVIDIA GPU UUID, run:

```bat
nvidia-smi -L
```

You should see something like:

```text
GPU 0: NVIDIA GeForce RTX ... (UUID: GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx)
```

Copy the `GPU-...` UUID into the batch file.

If you do not do this on a multi-GPU system, Ollama may accidentally use the wrong GPU or your integrated GPU.

---

## 4. KoboldCPP

KoboldCPP runs the local text-generation model.

The text model is what creates the actual character response.

Download KoboldCPP from:

```text
https://github.com/LostRuins/koboldcpp
```

You need to start KoboldCPP with an OpenAI-compatible API server enabled.

The project expects KoboldCPP to be available at:

```text
http://localhost:5001
```

The OpenAI-compatible chat endpoint used by this project is:

```text
http://localhost:5001/v1/chat/completions
```

### Recommended KoboldCPP Setup

For the current pipeline, the most stable tested setup is:

```text
KoboldCPP: CPU mode
GPU layers: 0
Batch size: 4096
Context size: 4096 or 8192
Port: 5001
OpenAI-compatible API: enabled
```

Why CPU mode?

The vision model can use a lot of GPU memory. If both KoboldCPP and Ollama fight for the same GPU, the system can freeze, slow down, or unload models.

A good starting setup is:

```text
GPU → Ollama vision model
CPU → KoboldCPP text model
```

CPU generation can be usable as long as the prompt is kept small. Very large character cards and long conversation history will slow down prompt processing.

---

## 5. A Local Text Model

KoboldCPP needs a GGUF model file.

This repository does not include model weights.

A tested model during development was:

```text
L3-8B-Stheno-v3.2-Q6_K-imat.gguf
```

You can use other GGUF models.

When choosing a model, consider:

* Smaller models are faster.
* Larger models may sound better but process prompts more slowly.
* CPU mode works best when the model and prompt are not too large.
* Character-heavy roleplay models can be fun for commentary.

Place your model somewhere outside the Git repo, for example:

```text
C:/Users/YourName/Downloads/ai_models/model-name.gguf
```

Then load it in KoboldCPP.

Do not commit model files to GitHub.

---

## 6. Vosk Speech Model

Vosk is used for offline speech-to-text.

This project does not include the Vosk model files.

Download a model from:

```text
https://alphacephei.com/vosk/models
```

Recommended starter model:

```text
vosk-model-small-en-us-0.15
```

After downloading, extract it into your project or models folder.

The final folder should contain files/folders like:

```text
am/
conf/
graph/
ivector/
README
```

Example final path:

```text
AICommentator/models/vosk/
```

Inside `models/vosk/`, you should directly see:

```text
am/
conf/
graph/
ivector/
```

Do not accidentally create this structure:

```text
models/vosk/vosk-model-small-en-us-0.15/am/
```

unless your config points to the inner folder.

In your config, set:

```yaml
paths:
  vosk_model_path: "models/vosk"
```

or use an absolute path:

```yaml
paths:
  vosk_model_path: "F:/AIPlayground/AICommentator/models/vosk"
```

Use forward slashes in YAML paths when possible.

---

## 7. Optional: AllTalk TTS

AllTalk can be used for higher-quality text-to-speech.

This is optional.

If AllTalk is not running, the pipeline can fall back to Windows TTS.

Default AllTalk endpoint expected by the project:

```text
http://127.0.0.1:7851
```

If you are just trying to get started, skip AllTalk at first. Use Windows TTS until the pipeline is working.

---

## Project Folder Structure

A normal project folder should look like this:

```text
AICommentator/
│
├─ main.py
├─ requirements.txt
├─ README.md
├─ .gitignore
├─ start_commentary_v3.bat
│
├─ config/
│  └─ default.yaml
│
├─ core/
├─ diagnostics/
├─ input/
├─ perception/
├─ intent/
├─ decision/
├─ llm/
├─ output/
├─ profiles/
├─ character/
├─ services/
│
├─ characters/
├─ models/
├─ logs/
├─ metrics/
└─ debug_screenshots/
```

Important folders:

```text
config/        Main settings.
profiles/      Game/profile-specific behavior.
characters/    Local character cards. Not committed to Git.
models/        Local model folders. Not committed to Git.
logs/          Runtime logs. Not committed to Git.
metrics/       Runtime metrics. Not committed to Git.
```

---

## Installation Steps From Scratch

Follow these steps in order.

---

## Step 1: Clone the Repository

```bat
git clone https://github.com/TheDevelML/A-link-to-the-parallel-universe-through-AI.git
cd A-link-to-the-parallel-universe-through-AI
```

If you are using your local development folder already, open Command Prompt in that folder.

---

## Step 2: Create a Python Virtual Environment

Recommended:

```bat
py -3.11 -m venv .venv
```

Activate it:

```bat
.venv\Scripts\activate
```

You should now see something like this at the start of your terminal line:

```text
(.venv)
```

---

## Step 3: Install Python Dependencies

```bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If installation fails, check your Python version first:

```bat
python --version
```

Python 3.11 is recommended.

---

## Step 4: Install and Prepare the Vosk Model

Create this folder:

```text
models/vosk/
```

Download and extract a Vosk model into that folder.

The path should look like:

```text
models/vosk/am/
models/vosk/conf/
models/vosk/graph/
models/vosk/ivector/
```

Then make sure your config points to it:

```yaml
paths:
  vosk_model_path: "models/vosk"
```

---

## Step 5: Start Ollama

Pull the vision model:

```bat
ollama pull qwen2.5vl:7b
```

Start Ollama:

```bat
ollama serve
```

If you are using the recommended GPU script, run:

```bat
start_ollama_vlm_gpu.bat
```

To test if Ollama is reachable, open:

```text
http://localhost:11434
```

or run:

```bat
curl http://localhost:11434
```

---

## Step 6: Start KoboldCPP

Open KoboldCPP.

Load your GGUF text model.

Recommended settings:

```text
Backend: CPU
GPU layers: 0
Batch size: 4096
Context size: 4096 or 8192
Port: 5001
OpenAI-compatible API: enabled
```

Make sure the server is running at:

```text
http://localhost:5001
```

---

## Step 7: Configure `config/default.yaml`

The important settings are:

```yaml
paths:
  vosk_model_path: "models/vosk"
  characters_dir: "characters"

profiles:
  active: generic
  fallback: generic

runtime:
  active_character: "Aurelion Sol"

vlm:
  base_url: "http://localhost:11434/v1/chat/completions"
  model: "qwen2.5vl:7b"

llm:
  base_url: "http://localhost:5001/v1/chat/completions"

logging:
  level: info
```

If you use a local path like:

```text
F:\AIPlayground\SillyTavern\data\default-user\characters
```

write it in YAML with forward slashes:

```yaml
paths:
  characters_dir: "F:/AIPlayground/SillyTavern/data/default-user/characters"
```

---

## Step 8: Add Character Cards

Character cards are optional but recommended.

Place character cards in:

```text
characters/
```

or point the config to your SillyTavern character folder.

Character cards are ignored by Git because they may include private prompts, copyrighted content, or personal data.

Smaller cards work better for live commentary.

Very large cards slow down prompt processing.

---

## Step 9: Run a Health Check

Once Ollama, KoboldCPP, and Vosk are ready, run:

```bat
start_commentary_v3.bat --health-only
```

A good result should say the startup health check passed.

AllTalk may show a warning if it is not running. That is okay if you are using Windows TTS fallback.

---

## Step 10: Start the Pipeline

Run:

```bat
start_commentary_v3.bat
```

The system should:

* Load config.
* Load profiles.
* Load the active character.
* Start the event bus.
* Start screen capture.
* Start Vosk STT.
* Start TTS.
* Connect to Ollama.
* Connect to KoboldCPP.

Try saying something like:

```text
Aurelion Sol, can you hear me?
```

or:

```text
What do you see?
```

The exact wake words depend on your config.

---

## Testing With a Game

Before starting a game test, make sure screen capture is looking at the correct monitor.

The VLM only sees what the capture system sees. If your terminal is on the captured monitor, the AI will describe the terminal instead of the game.

Recommended first test:

1. Start Ollama.
2. Start KoboldCPP.
3. Start AI Commentator.
4. Open your game on the captured monitor.
5. Ask: `What do you see?`
6. Check whether the AI describes the game or the wrong screen.

If it sees the wrong thing, change your capture monitor settings in the config.

---

## League of Legends Notes

The project includes a League profile, but the pipeline is designed to be universal.

League is not hardcoded as the only supported game.

For League testing:

```yaml
profiles:
  active: league
  fallback: generic
```

If the active profile remains `generic`, the system may still work, but it will not use League-specific interpretation rules.

The League profile is currently a starting point, not a perfect game coach.

Expect the AI to be better at:

* General observations
* Basic game state reactions
* Conversational banter
* Simple advice

than at:

* Precise build optimization
* High-level macro decisions
* Fast fight analysis
* Reading tiny UI details

---

## Recommended Runtime Setup

The best tested setup so far:

```text
Ollama VLM:
  Runs on NVIDIA GPU.

KoboldCPP LLM:
  Runs on CPU.

Speech-to-text:
  Vosk local model.

Text-to-speech:
  Windows TTS fallback.
```

Why this setup?

The VLM needs the GPU more than the text model does. If the text model and vision model both use the same GPU, they may fight over VRAM.

CPU text generation can be acceptable if:

* The character card is not huge.
* Conversation history is not too long.
* Prompt size stays below the comfortable batch/context range.

---

## Performance Tips

### Use smaller character cards

Large character cards slow down prompt processing.

A huge card might sound more detailed, but it can make the AI pause before responding.

For live commentary, short and sharp is better.

### Keep VLM usage intentional

Vision-language models are slower than text models.

Use VLM when the AI actually needs to look at the screen.

Simple conversation should not require vision.

### Keep logging at `info`

Debug logging is useful for development, but it can flood the terminal and even appear in captured frames.

Recommended for normal gameplay:

```yaml
logging:
  level: info
```

### Make sure the game is on the captured monitor

If the VLM describes your desktop, terminal, browser, or logs, capture is aimed at the wrong screen.

### Avoid running two heavy GPU models

If Ollama and KoboldCPP both use the same GPU, you may see freezes, slowdowns, or model reloads.

---

## Troubleshooting

### Error: `fatal: not a git repository`

You are not inside the project folder.

Run:

```bat
cd /d path\to\AICommentator
```

Then try the Git command again.

---

### Error: Vosk model missing

Check your config:

```yaml
paths:
  vosk_model_path: "models/vosk"
```

Then check that the folder contains:

```text
am/
conf/
graph/
ivector/
```

If those folders are nested one level deeper, update the config to point to the nested folder.

---

### Ollama is using the wrong GPU

Run:

```bat
nvidia-smi -L
```

Then force your GPU in your Ollama launcher:

```bat
set CUDA_VISIBLE_DEVICES=GPU-YOUR-GPU-UUID-HERE
```

Watch Ollama logs for:

```text
library=CUDA
NVIDIA GeForce RTX
```

If you see ROCm or an integrated GPU, Ollama may be using the wrong device.

---

### Ollama is slow or timing out

Check:

* Is the model running on GPU?
* Is `OLLAMA_CONTEXT_LENGTH` set to `4096`?
* Is another model using the GPU?
* Is the image size too large?
* Is the VLM being called too often?

Recommended Ollama settings:

```bat
set OLLAMA_CONTEXT_LENGTH=4096
set OLLAMA_NUM_PARALLEL=1
set OLLAMA_MAX_LOADED_MODELS=1
```

---

### KoboldCPP freezes before generating

This is usually prompt processing.

Possible causes:

* Character card is too large.
* Conversation history is too long.
* Context is too large.
* CPU batch settings are not ideal.
* The prompt has gone over the comfortable processing range.

Try:

```text
Smaller card
Shorter history
Context 4096 or 8192
Batch size 4096
CPU mode
```

---

### The AI talks too much

Reduce commentary frequency in the config or profile.

For live gameplay, short replies are usually better than long explanations.

---

### The AI describes the terminal instead of the game

Your capture monitor is wrong, or your terminal is on the captured monitor.

Move the terminal away or change the capture monitor index.

---

### AllTalk fails health check

If AllTalk is optional in your config, this is fine.

The pipeline can fall back to Windows TTS.

---

## Profiles

Profiles are what make the pipeline universal.

A profile tells the AI how to interpret a specific game or use case.

Examples:

```text
generic
league
minecraft
valorant
vtuber_reactive
coach
```

Profiles can define:

* Game vocabulary
* Visual state rules
* Intent hints
* Commentary style
* Game-specific advice
* Cooldowns
* Event mappings

League is just one profile. The long-term goal is to support many games.

---

## Characters

Characters control personality and style.

The system has been tested with character-card style personalities.

Examples:

```text
Aurelion Sol
Jinx
Generic commentator
Coach AI
Streamer AI
```

Character cards are not included in the repository.

Why?

* They may contain private prompts.
* They may contain copyrighted content.
* They may contain personal configuration.
* They may be large.

Use your own cards locally.

---

## GitHub Safety Notes

Do not commit:

```text
.venv/
models/
logs/
metrics/
debug_screenshots/
character cards
GGUF files
Vosk model files
.env files
private config files
API keys
```

The `.gitignore` is designed to prevent most of this automatically, but always check:

```bat
git status
```

before committing.

---

## Roadmap

### Current Project: AI Commentator

The current project focuses on real-time AI commentary.

Planned improvements:

* More game profiles
* Better League support
* Better capture targeting
* Better vision summaries
* Better response cooldowns
* Shorter/faster prompt modes
* Better TTS interruption
* More character support
* Easier setup scripts

---

## Future Expansion: Local Agentic AI Assistant

A future expansion will turn this architecture into a local AI assistant.

The goal is an assistant that can:

* Listen through voice commands
* Edit files
* Write code
* Debug errors
* Search the web
* Read documents
* Summarize information
* Control local workflows
* Run tools with permission
* Act like a local AI copilot

This project already contains many pieces needed for that future:

* Speech input
* Intent detection
* Local LLM routing
* Event-driven architecture
* TTS output
* Configurable personalities

---

## Future Expansion: Universal AI Game Companion

Another long-term goal is a universal AI character that can play and learn games.

The idea is to eventually build an AI companion that can:

* Watch any game
* Learn repeated mechanics
* Build memory over time
* Understand player habits
* Give better advice as it learns
* React naturally like a friend
* Possibly control game inputs in safe environments
* Become more useful the longer it plays with you

AI Commentator v3.0 is the beginning of that path.

---

## Privacy

This project is designed around local AI.

Depending on your setup, speech recognition, vision analysis, language generation, and TTS can all run locally.

However, you are responsible for your own configuration.

Do not commit private data.

Do not commit logs containing personal information.

Do not commit character cards unless you have the right to share them.

Do not commit model files.

---

## Disclaimer

This project is experimental.

It is not affiliated with Riot Games, League of Legends, Ollama, KoboldCPP, Vosk, SillyTavern, or any character/IP owners.

Game names, character names, and profile names are used only for compatibility, testing, and user-created local configuration.

---

## License

Choose a license before public release.

Recommended options:

* MIT License for maximum openness.
* Apache 2.0 if you want more explicit patent protection.
* GPL if you want derivative projects to remain open-source.

---

## Quick Start Summary

For people who already know what they are doing:

```bat
# 1. Clone repo
git clone https://github.com/TheDevelML/A-link-to-the-parallel-universe-through-AI.git
cd A-link-to-the-parallel-universe-through-AI

# 2. Create venv
py -3.11 -m venv .venv
.venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add Vosk model to models/vosk

# 5. Start Ollama VLM
ollama pull qwen2.5vl:7b
ollama serve

# 6. Start KoboldCPP on port 5001 with a GGUF model

# 7. Run health check
start_commentary_v3.bat --health-only

# 8. Run pipeline
start_commentary_v3.bat
```

If something fails, read the full setup sections above.
