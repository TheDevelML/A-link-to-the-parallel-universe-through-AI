\# AI Commentator v3.0



AI Commentator v3.0 is a local, modular AI commentary pipeline designed to watch gameplay, listen to the player, understand what is happening on screen, and respond through a character-driven voice.



The project is built around a simple idea:



> What if an AI character could sit with you while you play, react to what is happening, answer questions, give advice, and feel like a real companion?



This repository is the beginning of that larger system.



\---



\## Project Status



AI Commentator v3.0 is currently an experimental but functional local AI pipeline.



The current version supports:



\- Real-time microphone input

\- Offline speech-to-text using Vosk

\- Wake word / direct address detection

\- Screen capture

\- Local vision-language model integration through Ollama

\- Local text-generation model integration through KoboldCPP

\- Character-card based personality loading

\- Windows TTS fallback output

\- Optional AllTalk TTS support

\- Game/profile-specific behavior modules

\- A generic universal profile

\- A League of Legends test profile



This is not a finished commercial product. It is a working foundation for local AI commentary, local AI assistants, and eventually game-playing AI characters.



\---



\## Long-Term Vision



This project is only the first step.



The long-term goal is to build a broader local AI ecosystem made of multiple connected projects.



\### 1. AI Game Commentator



The current focus.



The AI watches gameplay, listens to the player, responds in character, and gives contextual commentary.



Possible future features:



\- Better game-specific profiles

\- Event detection

\- Faster visual understanding

\- Automatic highlight detection

\- Coaching modes

\- Streamer-style commentary modes

\- Multi-character commentary

\- Custom character personalities

\- Voice cloning / higher quality TTS

\- Memory across sessions



\### 2. Local Agentic AI Assistant



A future expansion of this system will become a local AI assistant with voice commands and agentic tools.



The goal is an assistant that can locally:



\- Edit files

\- Search the web

\- Read and summarize documents

\- Write and modify code

\- Manage projects

\- Run commands with permission

\- Help debug errors

\- Control local applications

\- Execute multi-step workflows

\- Respond naturally through voice



This would build on the same core ideas used in AI Commentator:



\- Speech input

\- Intent detection

\- Local LLMs

\- Tool routing

\- Memory

\- Event-driven architecture

\- Personality-driven interaction



\### 3. Universal AI Game Companion



The most ambitious future direction is a universal AI character that can play, learn, and adapt across games.



The eventual goal is not just an AI that comments on a game, but an AI companion that can:



\- Learn a game over time

\- Understand game rules visually

\- Recognize repeated mechanics

\- Give increasingly useful advice

\- React like a friend watching you play

\- Potentially control inputs in sandboxed environments

\- Develop game-specific memory

\- Build strategies from experience

\- Play alongside or against the user where possible



This project is the foundation for that larger direction.



\---



\## Core Idea



The pipeline is split into modular systems:



```text

Microphone

&#x20; → Speech-to-text

&#x20; → Intent detection

&#x20; → Decision engine

&#x20; → Optional vision request

&#x20; → Local LLM response

&#x20; → TTS output

