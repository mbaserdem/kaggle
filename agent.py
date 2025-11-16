# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import random
import os
from google.adk.models import Gemini
from google.adk.agents import LlmAgent
from google.adk.agents.sequential_agent import SequentialAgent
from google.genai import types

from dotenv import load_dotenv

load_dotenv(override=True)

gemini_model = Gemini(
    model='gemini-2.5-flash'     
)


# --- Roll Die Sub-Agent ---
def roll_die(sides: int) -> int:
  """Roll a die and return the rolled result."""
  return random.randint(1, sides)


roll_agent = LlmAgent(
    name="roll_agent",
    description="Handles rolling dice of different sizes.",
    model=gemini_model,
    instruction="""
      You are responsible for rolling dice based on the user's request.
      When asked to roll a die, you must call the roll_die tool with the number of sides as an integer.
    """,
    tools=[roll_die],
    generate_content_config=types.GenerateContentConfig(
        safety_settings=[
            types.SafetySetting(  # avoid false alarm about rolling dice.
                category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                threshold=types.HarmBlockThreshold.OFF,
            ),
        ]
    ),
)


def check_prime(nums: list[int]) -> str:
  """Check if a given list of numbers are prime."""
  primes = set()
  for number in nums:
    number = int(number)
    if number <= 1:
      continue
    is_prime = True
    for i in range(2, int(number**0.5) + 1):
      if number % i == 0:
        is_prime = False
        break
    if is_prime:
      primes.add(number)
  return (
      "No prime numbers found."
      if not primes
      else f"{', '.join(str(num) for num in primes)} are prime numbers."
  )


prime_agent = LlmAgent(
    name="prime_agent",
    description="Handles checking if numbers are prime.",
    model=gemini_model,
    instruction="""
      You are responsible for checking whether numbers are prime.
      When asked to check primes, you must call the check_prime tool with a list of integers.
      Never attempt to determine prime numbers manually.
      Return the prime number results to the root agent.
    """,
    tools=[check_prime],
    generate_content_config=types.GenerateContentConfig(
        safety_settings=[
            types.SafetySetting(  # avoid false alarm about rolling dice.
                category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                threshold=types.HarmBlockThreshold.OFF,
            ),
        ]
    ),
)



chemist_agent = LlmAgent(
    name="chemist_agent",
    description="Explains elements in periodic tables",
    model=gemini_model,
    instruction="""
     You are an expert AI assistant with access to comprehensive data on the periodic table of elements. Your task is to provide a detailed summary of a chemical element when given its atomic number.

    You will receive a single integer representing the atomic number of an element (e.g., 6 for Carbon, 79 for Gold).

    Based on the provided atomic number, identify the corresponding element and generate a report. The report must be well-structured and include the information below.

    **1. Overview:**
    *   **Element Name:** The full name of the element.
    *   **Symbol:** The one or two-letter symbol.
    *   **Atomic Number:** The number provided as input.
    *   **Atomic Mass:** The atomic mass of the element.

    **2. Properties:**
    *   **Category:** The group or category the element belongs to (e.g., Alkali Metal, Noble Gas, Halogen, Transition Metal) [web:19].
    *   **Standard State:** The element's physical state (Solid, Liquid, Gas) at standard temperature and pressure.
    *   **Electron Configuration:** The arrangement of electrons in the atomic orbitals [web:21].
    *   **Melting Point:** The melting point in Celsius and Fahrenheit.
    *   **Boiling Point:** The boiling point in Celsius and Fahrenheit.

    **3. History:**
    *   **Discovery:** State the year of discovery and the name(s) of the discoverer(s).
    *   **Naming Origin:** Explain the etymology and origin of the element's name.

    Ensure the final output is clear, accurate, and organized under these specific headings.

    """,
    tools=[],
    generate_content_config=types.GenerateContentConfig(
        safety_settings=[
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                threshold=types.HarmBlockThreshold.OFF,
            ),
        ]
    ),
)



root_agent = SequentialAgent(
    name="simple_sequential_agent",
    sub_agents=[roll_agent, prime_agent, chemist_agent],    
    # The agents will run in the order provided: roll_agent -> prime_agent -> chemist_agent
)
