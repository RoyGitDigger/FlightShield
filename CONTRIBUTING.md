# Contributing to FlightShield

Thank you for your interest in contributing to FlightShield! This document provides guidelines for contributing to the project.

## Development Setup

1. Fork the repository
2. Clone your fork: `git clone https://github.com/yourusername/FlightShield.git`
3. Create a virtual environment: `python -m venv venv`
4. Activate the virtual environment:
   - Windows: `venv\Scripts\activate`
   - Unix: `source venv/bin/activate`
5. Install dependencies: `pip install -r requirements.txt`
6. Initialize the database: `python main.py init`

## Code Style

- Follow PEP 8 guidelines
- Use meaningful variable and function names
- Add docstrings to functions and classes
- Keep functions focused and modular
- Maximum line length: 100 characters

## Testing

- Write unit tests for new features
- Test with sample data before committing
- Ensure all existing tests pass
- Test the dashboard after UI changes

## Commit Guidelines

- Use clear, descriptive commit messages
- Reference issues when applicable
- Keep commits atomic and focused
- Squash related commits before PR

## Pull Request Process

1. Create a new branch from `main`
2. Make your changes
3. Write tests if applicable
4. Ensure all tests pass
5. Submit a pull request with description
6. Address review feedback

## Project Structure

- `core/` - Shared utilities and database
- `src/flightshield/` - ADS-B spoofing detection
- `src/missionviz/` - Flight test analytics
- `dashboard/` - Web interface
- `tests/` - Test files

## Questions

Contact the maintainers or open an issue for questions.
