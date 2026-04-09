# Reflection Agent

A self-improving AI agent that uses iterative reflection to enhance Twitter content through critique and revision cycles.

## How It Works

```
User Request → GENERATE → REFLECT → GENERATE → REFLECT → ... → Final Output
```

The agent uses two LLM chains working together:
- **Generation Chain**: Creates and revises tweets
- **Reflection Chain**: Critiques content and provides improvement recommendations

The loop continues for ~3 iterations (stops when >6 messages), automatically refining the output each cycle.

## Usage

```bash
python main.py
```

## Components

- `chains.py`: Defines generation and reflection prompt chains
- `main.py`: LangGraph workflow that orchestrates the generate-reflect loop
