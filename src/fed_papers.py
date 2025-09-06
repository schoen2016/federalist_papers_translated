"""
fed_papers.py

Implements the tasks described in the file header:
- Read ../fed_paper/fed_papers.txt
- Treat each non-empty line as a unit to translate (no merging/splitting)
- Translate each line into modern sentence structure using the OpenAI API
- Write ../fed_paper/modern_fed_papers.md with per-essay sections and a side-by-side table
- Preserve a strict one-to-one mapping: do not add or remove sentences

Environment/configuration:
- Set OPENAI_API_KEY in your environment. Optional OPENAI_MODEL (default: gpt-4o)
- Optional: OPENAI_BASE_URL to use a compatible endpoint

CLI examples (PowerShell):
	python .\\src\\fed_papers.py
	python .\\src\\fed_papers.py --dry-run  # No API calls; echoes original text
	python .\\src\\fed_papers.py --max-lines 20  # Limit per-essay lines for a quick run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import re


# ----------------------------
# Data structures and parsing
# ----------------------------


@dataclass
class Essay:
	title: str
	lines: List[str] = field(default_factory=list)


HEADER_PATTERNS = [
	re.compile(r"^\s*(?:THE\s+)?FEDERALIST\s+No\.\s*(\d+)\b.*", re.IGNORECASE),
	re.compile(r"^\s*Federalist\s+No\.\s*(\d+)\b.*", re.IGNORECASE),
	re.compile(r"^\s*No\.\s*(\d+)\b.*", re.IGNORECASE),  # fallback
]


def is_header(line: str) -> Tuple[bool, Optional[str]]:
	"""Return (is_header, header_title)."""
	for pat in HEADER_PATTERNS:
		m = pat.match(line)
		if m:
			num = m.group(1)
			return True, f"Federalist No. {num}"
	return False, None


def should_skip_translation(line: str) -> bool:
	"""Return True if this line should not be translated (titles, headers, blank lines, etc.)."""
	# Skip blank or whitespace-only lines
	if not line.strip():
		return True
	
	# Skip Federalist headers
	is_hdr, _ = is_header(line)
	if is_hdr:
		return True
	
	# Skip common title/metadata patterns
	stripped = line.strip()
	
	# Skip lines that are all uppercase and short (likely titles), but allow longer content
	if len(stripped) < 50 and stripped.isupper():
		return True
	
	# Skip specific metadata patterns
	metadata_patterns = [
		r"^For the Independent Journal",
		r"^Published in ",
		r"^Written by ",
		r"^Author:",
		r"^Date:",
		r"^PUBLIUS\s*$",
		r"^HAMILTON\s*$",
		r"^MADISON\s*$", 
		r"^JAY\s*$",
		r"^\w+DAY, \w+ \d+, \d+",  # Date patterns like "FRIDAY, NOVEMBER 20, 1787"
	]
	
	for pattern in metadata_patterns:
		if re.match(pattern, stripped, re.IGNORECASE):
			return True
	
	# Skip very short lines that are likely section breaks or standalone words
	if len(stripped) < 5:
		return True
		
	return False



def split_sentences(text: str) -> List[str]:
	"""Split text into sentences using regex (no NLTK dependency)."""
	# Naive regex: splits on .!? followed by whitespace or end, keeps abbreviations together in most cases
	sentence_end_re = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9\"\'])')
	return [s.strip() for s in sentence_end_re.split(text) if s.strip()]

def parse_essays(text: str) -> List[Essay]:
	"""Parse the file into essays based on common header patterns, splitting body into sentences."""
	essays: List[Essay] = []
	current: Optional[Essay] = None
	any_headers = False

	for raw in text.splitlines():
		line = raw.rstrip("\n")
		is_hdr, title = is_header(line)
		if is_hdr:
			any_headers = True
			if current and current.lines:
				essays.append(current)
			# Use the header line as the essay title; also keep it as content (not split)
			current = Essay(title=title or "Essay", lines=[line])
		else:
			if current is None:
				# Start a default essay if content precedes any header
				current = Essay(title="Essay 1", lines=[])
			# Only split non-header, non-empty lines
			if line.strip():
				# If the line looks like a metadata/header (all caps, short, or To the People...), don't split
				if (
					len(line.strip()) < 60 and
					(line.strip().isupper() or line.strip().startswith("To the People") or line.strip().startswith("For the ") or line.strip().startswith("From the "))
				):
					current.lines.append(line)
				else:
					for sent in split_sentences(line):
						current.lines.append(sent)
			else:
				current.lines.append("")

	if current is not None:
		essays.append(current)

	if not any_headers and essays:
		# Normalize titles if we didn't detect any headers
		for idx, e in enumerate(essays, start=1):
			e.title = f"Essay {idx}"

	return essays


# ----------------------------
# OpenAI translation utilities
# ----------------------------


def get_openai_client():
	"""Create an OpenAI client using environment variables.

	Requires OPENAI_API_KEY. Respects OPENAI_BASE_URL if set.
	"""
	try:
		from openai import OpenAI
	except Exception as exc:  # pragma: no cover - import-time guard
		print(
			"Missing dependency 'openai'. Install with: pip install openai",
			file=sys.stderr,
		)
		raise

	api_key = os.getenv("OPENAI_API_KEY")
	if not api_key:
		raise RuntimeError(
			"OPENAI_API_KEY is not set. Please set it in your environment.")

	base_url = os.getenv("OPENAI_BASE_URL")
	if base_url:
		return OpenAI(api_key=api_key, base_url=base_url)
	return OpenAI(api_key=api_key)


def translate_line(
	client,
	model: str,
	line: str,
	temperature: float = 0.2,
	max_tokens: int = 200,
	retries: int = 3,
	retry_backoff: float = 2.0,
) -> str:
	"""Translate a single line into modern English with strict one-to-one mapping.

	- If the line is blank/whitespace, returns an empty string without API calls.
	- Ensures the result is a single line (newlines are collapsed to spaces).
	- Retries on transient errors.
	"""
	if not line.strip():
		return ""

	system_prompt = (
		"You are a precise translator that rewrites sentences into clear modern English. "
		"Preserve the exact meaning, entities, and logical structure. Do not summarize, "
		"omit, or add information. Return a single line only, with no extra commentary."
	)

	user_prompt = (
		"Translate the following line into modern English, as a single line.\n\n"
		f"Original: {line}\n\n"
		"Rules: Do not add or remove any content. Keep names, references, and logical "
		"relationships intact. Output only the translation, no quotes or markdown."
	)

	last_err: Optional[BaseException] = None
	for attempt in range(1, retries + 1):
		try:
			resp = client.chat.completions.create(
				model=model,
				messages=[
					{"role": "system", "content": system_prompt},
					{"role": "user", "content": user_prompt},
				],
				temperature=temperature,
				max_tokens=max_tokens,
			)
			content = (resp.choices[0].message.content or "").strip()
			# Normalize to a single line
			content = " ".join(content.split())
			# Remove surrounding quotes if present
			if len(content) >= 2 and (
				(content.startswith('"') and content.endswith('"'))
				or (content.startswith("'") and content.endswith("'"))
			):
				content = content[1:-1].strip()
			return content
		except Exception as e:  # pragma: no cover - network behavior
			last_err = e
			if attempt < retries:
				time.sleep(retry_backoff * attempt)
			else:
				raise

	# Shouldn't reach here
	if last_err:
		raise last_err
	return ""


# ----------------------------
# Caching
# ----------------------------


def load_cache(cache_path: Path) -> Dict[str, str]:
	if not cache_path.exists():
		return {}
	try:
		return json.loads(cache_path.read_text(encoding="utf-8"))
	except Exception:
		return {}


def save_cache(cache_path: Path, cache: Dict[str, str], create_backup: bool = False) -> None:
	# Create backup if requested and cache file exists
	if create_backup and cache_path.exists():
		backup_path = cache_path.with_suffix(f".backup.{int(time.time())}.json")
		try:
			import shutil
			shutil.copy2(cache_path, backup_path)
			print(f"[BACKUP] Cache backed up to {backup_path.name}", file=sys.stderr)
		except Exception as e:
			print(f"[WARNING] Failed to create cache backup: {e}", file=sys.stderr)
	
	cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def cleanup_old_backups(cache_path: Path, keep_count: int = 5) -> None:
	"""Remove old backup files, keeping only the most recent ones."""
	backup_pattern = cache_path.stem + ".backup.*.json"
	backup_files = sorted(
		cache_path.parent.glob(backup_pattern),
		key=lambda p: p.stat().st_mtime,
		reverse=True
	)
	
	if len(backup_files) > keep_count:
		for backup_file in backup_files[keep_count:]:
			try:
				backup_file.unlink()
				print(f"[CLEANUP] Removed old backup {backup_file.name}", file=sys.stderr)
			except Exception as e:
				print(f"[WARNING] Failed to remove backup {backup_file.name}: {e}", file=sys.stderr)


# ----------------------------
# Markdown output
# ----------------------------


def esc_md_cell(text: str) -> str:
	# Escape table pipe and ensure single-line
	text = text.replace("|", "\\|")
	text = text.replace("\n", " ")
	return text


def compile_markdown(essays: List[Essay], translations: List[List[str]]) -> str:
	"""Build the Markdown document with per-essay sections and side-by-side table."""
	out: List[str] = []
	for idx, (essay, modern_lines) in enumerate(zip(essays, translations), start=1):
		title = essay.title if essay.title.strip() else f"Essay {idx}"
		out.append(f"## {title}")
		out.append("")
		out.append("| Original | Modern |")
		out.append("|---|---|")
		for orig, mod in zip(essay.lines, modern_lines):
			out.append(f"| {esc_md_cell(orig)} | {esc_md_cell(mod)} |")
		out.append("")
	return "\n".join(out).rstrip() + "\n"


def compile_translation_only_markdown(essays: List[Essay], translations: List[List[str]]) -> str:
	"""Build the Markdown document with only the modern translations (no side-by-side table)."""
	out: List[str] = []
	for idx, (essay, modern_lines) in enumerate(zip(essays, translations), start=1):
		title = essay.title if essay.title.strip() else f"Essay {idx}"
		out.append(f"## {title}")
		out.append("")
		for modern_line in modern_lines:
			if modern_line.strip():
				out.append(modern_line)
			else:
				out.append("")  # Preserve blank lines
		out.append("")
	return "\n".join(out).rstrip() + "\n"


# ----------------------------
# Token estimation and batch management
# ----------------------------

def estimate_tokens(text: str) -> int:
	"""Rough token estimation: ~4 characters per token for English text."""
	return len(text) // 4

def estimate_prompt_tokens(lines: List[str]) -> int:
	"""Estimate total tokens for a batch including prompt overhead."""
	# Create the same numbered format as in translate_batch
	numbered_lines = []
	for i, line in enumerate(lines, 1):
		if line.strip():
			numbered_lines.append(f"{i}. {line}")
		else:
			numbered_lines.append(f"{i}. [EMPTY LINE]")
	
	input_text = "\n".join(numbered_lines)
	
	# Estimate prompt overhead (system message + instructions + formatting)
	prompt_overhead = f"""Translate the following {len(lines)} sentences from 18th-century English to modern English. 

CRITICAL REQUIREMENTS:
- You must return exactly {len(lines)} translations, one for each numbered input
- Maintain the exact same numbering (1, 2, 3, etc.)
- Do not combine, split, or skip any sentences
- If a line is "[EMPTY LINE]", respond with the same number and "[EMPTY LINE]" 
- Preserve the meaning while using modern vocabulary and sentence structure

INPUT SENTENCES:


RESPONSE FORMAT - Exactly {len(lines)} numbered translations:"""
	
	system_message = "You are a translator specializing in modernizing 18th-century English text. You always maintain a strict 1-to-1 sentence mapping and never add, remove, or combine sentences."
	
	total_prompt = system_message + prompt_overhead + input_text
	return estimate_tokens(total_prompt)

def calculate_safe_batch_size(lines: List[str], max_tokens: int = 8000) -> int:
	"""Calculate the largest batch size that stays under the token limit."""
	if not lines:
		return 0
	
	# First check if even a single line exceeds the limit
	single_line_tokens = estimate_prompt_tokens([lines[0]])
	if single_line_tokens > max_tokens:
		print(f"[WARNING] Single line exceeds token limit: {single_line_tokens} tokens", file=sys.stderr)
		return 0
	
	# Binary search for the optimal batch size
	# Use the full length of available lines, not an arbitrary cap
	left, right = 1, len(lines)
	best_size = 1
	
	while left <= right:
		mid = (left + right) // 2
		test_batch = lines[:mid]
		estimated_tokens = estimate_prompt_tokens(test_batch)
		
		# Add 5% safety margin to account for estimation inaccuracies
		safe_limit = int(max_tokens * 0.95)
		if estimated_tokens <= safe_limit:
			best_size = mid
			left = mid + 1
		else:
			right = mid - 1
	
	return best_size


def analyze_expansion_scenarios(essays: List[Essay], current_max_essays: Optional[int], max_requests: int, cache: Dict[str, str]) -> None:
	"""
	Analyze token distribution scenarios for adding 1-2 more essays and provide recommendations.
	
	Args:
		essays: All available essays
		current_max_essays: Current essay limit (None if no limit)
		max_requests: Maximum allowed requests
		cache: Translation cache to exclude already translated lines
	"""
	if current_max_essays is None:
		return  # No expansion analysis if processing all essays
	
	total_essays = len(essays)
	if current_max_essays >= total_essays:
		return  # Already processing all essays
	
	print("", file=sys.stderr)
	print("[EXPANSION] Token utilization scenarios for additional essays:", file=sys.stderr)
	print("=" * 60, file=sys.stderr)
	
	# Analyze current scenario - only count lines that would need LLM translation
	current_lines = []
	for i, essay in enumerate(essays[:current_max_essays]):
		for line in essay.lines:
			if not should_skip_translation(line) and line not in cache:  # Exclude cached lines for realistic token counts
				current_lines.append(line)
	
	current_tokens = sum(estimate_prompt_tokens([line]) for line in current_lines)
	
	# Analyze scenarios with +1 and +2 essays
	scenarios = [
		("Current", current_max_essays, current_lines),
	]
	
	for additional in [1, 2]:
		new_max = min(current_max_essays + additional, total_essays)
		if new_max == current_max_essays:
			continue
			
		new_lines = []
		for i, essay in enumerate(essays[:new_max]):
			for line in essay.lines:
				if not should_skip_translation(line) and line not in cache:  # Exclude cached lines for realistic token counts
					new_lines.append(line)
		
		scenarios.append((f"+{additional} essay{'s' if additional > 1 else ''}", new_max, new_lines))
	
	# Display scenarios - use proper batch token estimation
	for scenario_name, essay_count, lines in scenarios:
		# Always show current scenario, even if no lines need translation
		if not lines and scenario_name != "Current":
			continue
		
		if not lines:  # Handle case where current scenario has no lines needing translation
			print(f"  {scenario_name:12} ({essay_count:2} essays):   0 lines, "
				  f"    0 tokens → 0 requests (all lines cached)", file=sys.stderr)
		else:
			# Calculate optimal number of requests based on token limits (not max_requests)
			safe_batch_size = calculate_safe_batch_size(lines, max_tokens=8000)
			optimal_requests = max(1, (len(lines) + safe_batch_size - 1) // safe_batch_size)  # Round up division
			
			# Use optimal requests for token distribution, not max_requests
			optimized_batches = optimize_token_distribution(lines, optimal_requests, max_tokens=8000)
			
			if optimized_batches:
				total_tokens = estimate_prompt_tokens(lines)
				avg_tokens = total_tokens / len(optimized_batches)
				avg_percent = (avg_tokens / 8000) * 100
				
				print(f"  {scenario_name:12} ({essay_count:2} essays): {len(lines):3} lines, "
					  f"{total_tokens:5} tokens → {len(optimized_batches):2} requests, "
					  f"avg {avg_tokens:.0f} tokens/req ({avg_percent:.1f}% of limit)", file=sys.stderr)
	
	# Provide recommendations
	if len(scenarios) > 1:
		print("", file=sys.stderr)
		print("[RECOMMENDATION] Token utilization analysis:", file=sys.stderr)
		
		# Find the scenario with best token utilization - include current scenario in comparison
		best_scenario = None
		best_efficiency = 0
		
		for scenario_name, essay_count, lines in scenarios:  # Include current scenario
			if not lines:  # Skip scenarios with no lines needing translation
				continue
				
			# Calculate optimal requests for this scenario
			safe_batch_size = calculate_safe_batch_size(lines, max_tokens=8000)
			optimal_requests = max(1, (len(lines) + safe_batch_size - 1) // safe_batch_size)
			
			optimized_batches = optimize_token_distribution(lines, optimal_requests, max_tokens=8000)
			
			if optimized_batches:
				total_tokens = estimate_prompt_tokens(lines)
				avg_tokens = total_tokens / len(optimized_batches)
				avg_percent = (avg_tokens / 8000) * 100
				
				# Simple efficiency: higher token utilization is better (up to reasonable limits)
				if avg_percent <= 95:  # Don't go over 95% to leave safety margin
					efficiency = avg_percent
				else:
					efficiency = 95 - (avg_percent - 95) * 2  # Penalize going over 95%
				
				if efficiency > best_efficiency:
					best_efficiency = efficiency
					best_scenario = (scenario_name, essay_count, avg_tokens, avg_percent, len(optimized_batches))
		
		if best_scenario:
			scenario_name, essay_count, avg_tokens, avg_percent, num_requests = best_scenario
			
			if scenario_name == "Current":
				print(f"  → Current setting is optimal (--max-essays {essay_count})", file=sys.stderr)
				print(f"    Best token utilization: {avg_tokens:.0f} tokens/req ({avg_percent:.1f}% of limit)", file=sys.stderr)
			else:
				print(f"  → Consider {scenario_name.lower()} (--max-essays {essay_count})", file=sys.stderr)
				print(f"    Better token utilization: {avg_tokens:.0f} tokens/req ({avg_percent:.1f}% of limit)", file=sys.stderr)
			
			# Additional recommendation based on token utilization
			if avg_percent < 60:
				print(f"    💡 Token usage is low - you could add even more essays for better efficiency", file=sys.stderr)
			elif 70 <= avg_percent <= 85:
				print(f"    ✨ Excellent token utilization - this is optimal!", file=sys.stderr)
			elif avg_percent > 90:
				print(f"    ⚠️  High token usage - consider staying with current setting", file=sys.stderr)


def optimize_token_distribution(lines: List[str], num_requests: int, max_tokens: int = 8000) -> List[List[str]]:
	"""
	Redistribute lines across requests to balance token usage while keeping sentences intact.
	
	Args:
		lines: List of lines to distribute
		num_requests: Target number of requests (will not exceed this)
		max_tokens: Maximum tokens per request
	
	Returns:
		List of batches, where each batch is a list of lines
	"""
	if not lines or num_requests <= 0:
		return []
	
	# Calculate token count for each line
	line_tokens = []
	for line in lines:
		tokens = estimate_prompt_tokens([line])
		line_tokens.append((line, tokens))
	
	# Initialize batches
	batches = [[] for _ in range(num_requests)]
	batch_tokens = [0] * num_requests
	
	# Sort lines by token count (largest first) for better distribution
	line_tokens.sort(key=lambda x: x[1], reverse=True)
	
	# Distribute lines using a greedy algorithm - assign each line to the batch with the lowest current token count
	for line, tokens in line_tokens:
		# Find the batch with minimum tokens that can accommodate this line
		best_batch_idx = -1
		min_tokens = float('inf')
		
		for i in range(num_requests):
			# Check if adding this line would exceed token limit (use 90% of limit for more conservative packing)
			target_tokens = int(max_tokens * 0.90)  # More conservative to prevent API errors
			estimated_new_tokens = estimate_prompt_tokens(batches[i] + [line])
			if estimated_new_tokens <= target_tokens and batch_tokens[i] < min_tokens:
				min_tokens = batch_tokens[i]
				best_batch_idx = i
		
		# If no batch can fit at 90% utilization, try at 95% utilization as fallback
		if best_batch_idx == -1:
			for i in range(num_requests):
				target_tokens = int(max_tokens * 0.95)  # Slightly less conservative fallback
				estimated_new_tokens = estimate_prompt_tokens(batches[i] + [line])
				if estimated_new_tokens <= target_tokens and batch_tokens[i] < min_tokens:
					min_tokens = batch_tokens[i]
					best_batch_idx = i
		
		# If we found a suitable batch, add the line there
		if best_batch_idx != -1:
			batches[best_batch_idx].append(line)
			batch_tokens[best_batch_idx] = estimate_prompt_tokens(batches[best_batch_idx])
		else:
			# If no batch can accommodate, add to the one with minimum tokens (this shouldn't happen with proper planning)
			min_batch_idx = batch_tokens.index(min(batch_tokens))
			batches[min_batch_idx].append(line)
			batch_tokens[min_batch_idx] = estimate_prompt_tokens(batches[min_batch_idx])
			print(f"[WARNING] Line forced into batch {min_batch_idx + 1}, may exceed token limit", file=sys.stderr)
	
	# Remove empty batches and return only non-empty ones
	non_empty_batches = [batch for batch in batches if batch]
	return non_empty_batches

# ----------------------------
# Main execution
# ----------------------------


MAX_REQUESTS = 15  # Default maximum number of API requests for the entire translation

def run(
	input_path: Path,
	output_path: Path,
	cache_path: Path,
	model: str,
	dry_run: bool = False,
	max_lines: Optional[int] = None,
	max_essays: Optional[int] = None,
	max_requests: int = MAX_REQUESTS,
	allow_partial: bool = False,
	auto_confirm: bool = False,
	enable_backup: bool = True,
):
	# Read source text
	if not input_path.exists():
		raise FileNotFoundError(f"Input file not found: {input_path}")
	text = input_path.read_text(encoding="utf-8")

	essays = parse_essays(text)
	if not essays:
		raise RuntimeError("No content found in input file.")

	# Limit the number of essays if specified
	all_essays = essays  # Keep reference to all essays for expansion analysis
	if max_essays is not None and max_essays > 0:
		if max_essays < len(essays):
			essays = essays[:max_essays]
			print(f"[INFO] Processing only the first {max_essays} essays (out of {len(all_essays)} total)", file=sys.stderr)

	# Prepare cache
	cache = load_cache(cache_path)
	
	# Initialize tracking variables
	used_llm = False

	# Collect all lines that need translation (not in cache)
	all_lines_to_translate: List[str] = []
	line_positions: List[Tuple[int, int]] = []  # (essay_idx, line_idx) for each line to translate
	
	lines_used = 0
	for essay_idx, essay in enumerate(essays):
		if max_lines is not None and lines_used >= max_lines:
			break
		
		remaining = max_lines - lines_used if max_lines is not None else None
		lines_iter = essay.lines[:remaining] if remaining is not None else essay.lines
		
		for line_idx, line in enumerate(lines_iter):
			lines_used += 1
			
			# Skip translation for title lines, blank lines, headers, etc.
			if not should_skip_translation(line) and line not in cache:
				all_lines_to_translate.append(line)
				line_positions.append((essay_idx, line_idx))
			
			if max_lines is not None and lines_used >= max_lines:
				break

	# Calculate batch size based on token limits and maximum requests
	total_lines_to_translate = len(all_lines_to_translate)
	
	# Count lines by category for reporting
	total_lines_processed = 0
	total_lines_skipped = 0
	total_lines_cached = 0
	
	for essay in essays:
		for line in essay.lines:
			total_lines_processed += 1
			if should_skip_translation(line):
				total_lines_skipped += 1
			elif line in cache:
				total_lines_cached += 1
			# else: would need translation (counted in total_lines_to_translate)
	
	if total_lines_skipped > 0:
		print(f"[INFO] Skipping translation for {total_lines_skipped} lines (titles, headers, blank lines, metadata)", file=sys.stderr)
	
	if total_lines_cached > 0:
		print(f"[INFO] Using cached translations for {total_lines_cached} lines (no API requests needed)", file=sys.stderr)
	
	# Show expansion scenarios for better token utilization
	analyze_expansion_scenarios(all_essays, max_essays, max_requests, cache)
	
	# Show batch planning information even in dry run for transparency
	if total_lines_to_translate > 0:
		# Calculate total tokens needed for all lines
		total_tokens_needed = estimate_prompt_tokens(all_lines_to_translate)
		
		# Calculate theoretical minimum requests based on total tokens (allowing up to 90% utilization for safety)
		target_tokens_per_request = int(8000 * 0.90)  # More conservative target for safety
		min_requests_needed = (total_tokens_needed + target_tokens_per_request - 1) // target_tokens_per_request
		
		# Also calculate safe batch size as a fallback method
		safe_batch_size = calculate_safe_batch_size(all_lines_to_translate, max_tokens=8000)
		safe_requests_needed = (total_lines_to_translate + safe_batch_size - 1) // safe_batch_size
		
		# Use the more aggressive estimate (fewer requests) but with a minimum based on safe batch size
		min_requests_needed = max(min_requests_needed, safe_requests_needed)
		
		print(f"[INFO] Total tokens needed: ~{total_tokens_needed} across {total_lines_to_translate} lines", file=sys.stderr)
		print(f"[INFO] Theoretical minimum requests (90% utilization): {(total_tokens_needed + target_tokens_per_request - 1) // target_tokens_per_request}", file=sys.stderr)
		
		# Check if we can process all lines within the request limit (applies to both dry-run and real execution)
		if min_requests_needed > max_requests:
			if not allow_partial:
				print(f"[ERROR] Cannot process all {total_lines_to_translate} lines within {max_requests} request limit.", file=sys.stderr)
				print(f"[ERROR] Token limits require at least {min_requests_needed} requests to process all lines.", file=sys.stderr)
				print(f"[ERROR] No requests will be made to avoid partial processing.", file=sys.stderr)
				print(f"[SOLUTION] Use one of these options:", file=sys.stderr)
				print(f"  1. --max-requests {min_requests_needed}  (to process all lines)", file=sys.stderr)
				print(f"  2. --allow-partial  (to process only the first {max_requests * safe_batch_size} lines)", file=sys.stderr)
				if dry_run:
					print(f"[INFO] Dry run mode - no API calls would be made anyway", file=sys.stderr)
				return
			else:
				# Limit the lines to what can fit within the request limit
				max_lines_that_fit = max_requests * safe_batch_size
				print(f"[WARNING] Token limits require at least {min_requests_needed} requests to translate all {total_lines_to_translate} lines", file=sys.stderr)
				print(f"[WARNING] You specified {max_requests} requests with --allow-partial. Only the first {max_lines_that_fit} lines will be processed.", file=sys.stderr)
				
				# Truncate the lines to what fits within the request limit
				all_lines_to_translate = all_lines_to_translate[:max_lines_that_fit]
				total_lines_to_translate = len(all_lines_to_translate)
				print(f"[INFO] Reduced to {total_lines_to_translate} lines to fit within {max_requests} request limit", file=sys.stderr)
				
				# Recalculate everything with the reduced line count for optimal distribution
				total_tokens_needed = estimate_prompt_tokens(all_lines_to_translate)
				target_tokens_per_request = int(8000 * 0.90)  # More conservative target
				optimal_requests_for_truncated = (total_tokens_needed + target_tokens_per_request - 1) // target_tokens_per_request
				min_requests_needed = min(optimal_requests_for_truncated, max_requests)
				
				print(f"[INFO] Truncated set needs ~{total_tokens_needed} tokens, optimal requests: {optimal_requests_for_truncated}", file=sys.stderr)
		
		# When processing all essays (no max_essays limit), use optimal requests if no max_requests limit specified
		# If max_requests is specified even with all essays, respect that limit
		# Note: if allow_partial was used, all_lines_to_translate may have been truncated above
		if max_essays is None and max_requests == 15:  # 15 is the default, so user didn't specify a limit
			actual_requests_needed = min_requests_needed  # Use optimal number, not constrained by max_requests
			print(f"[INFO] Batch planning: {total_lines_to_translate} lines to translate", file=sys.stderr)
			print(f"[INFO] Max safe batch size: {safe_batch_size} lines per request (~8000 tokens)", file=sys.stderr)
			print(f"[INFO] Optimal requests needed: {actual_requests_needed} (processing all essays)", file=sys.stderr)
		else:
			actual_requests_needed = min(min_requests_needed, max_requests)
			print(f"[INFO] Batch planning: {total_lines_to_translate} lines to translate", file=sys.stderr)
			print(f"[INFO] Max safe batch size: {safe_batch_size} lines per request (~8000 tokens)", file=sys.stderr)
			print(f"[INFO] Requests needed: {actual_requests_needed} out of {max_requests} available", file=sys.stderr)
		
		# Show sequential (non-optimized) breakdown for comparison (limit display to first 20 for readability)
		print(f"[INFO] Sequential batch breakdown:", file=sys.stderr)
		sequential_batches = []
		display_limit = min(actual_requests_needed, 20)  # Limit display to first 20 requests
		for i in range(actual_requests_needed):
			start_idx = i * safe_batch_size
			end_idx = min(start_idx + safe_batch_size, len(all_lines_to_translate))
			if start_idx < len(all_lines_to_translate):
				batch = all_lines_to_translate[start_idx:end_idx]
				sequential_batches.append(batch)
				if i < display_limit:  # Only display first 20 requests
					estimated_tokens = estimate_prompt_tokens(batch)
					print(f"[INFO]   Request {i + 1}: {len(batch)} lines, ~{estimated_tokens} tokens ({estimated_tokens/8000*100:.1f}% of limit)", file=sys.stderr)
		
		if actual_requests_needed > display_limit:
			print(f"[INFO]   ... (showing first {display_limit} of {actual_requests_needed} total requests)", file=sys.stderr)
		
		# Optimize token distribution across requests
		optimized_batches = optimize_token_distribution(all_lines_to_translate, actual_requests_needed, max_tokens=8000)
		
		# Show detailed token estimates for each optimized request
		print(f"[INFO] Optimized token distribution across {len(optimized_batches)} requests:", file=sys.stderr)
		total_optimized_tokens = 0
		for i, batch in enumerate(optimized_batches):
			estimated_tokens = estimate_prompt_tokens(batch)
			total_optimized_tokens += estimated_tokens
			print(f"[INFO]   Request {i + 1}: {len(batch)} lines, ~{estimated_tokens} tokens ({estimated_tokens/8000*100:.1f}% of limit)", file=sys.stderr)
		
		print(f"[INFO] Total optimized tokens: ~{total_optimized_tokens} across {len(optimized_batches)} requests", file=sys.stderr)
		
		if max_essays is None:
			print(f"[INFO] Using optimal distribution: {len(optimized_batches)} requests for all essays", file=sys.stderr)
		elif min_requests_needed <= max_requests:
			print(f"[INFO] Efficient: Will use exactly {len(optimized_batches)} requests (saving {max_requests - len(optimized_batches)} unused requests)", file=sys.stderr)
		else:
			print(f"[WARNING] Would need {min_requests_needed} requests to process all lines, but limit is {max_requests}", file=sys.stderr)
	
	if total_lines_to_translate > 0 and not dry_run:
		# Calculate safe batch size based on token limits - maximize tokens per request
		safe_batch_size = calculate_safe_batch_size(all_lines_to_translate, max_tokens=8000)
		
		# Calculate minimum requests needed to handle all lines with token limit
		min_requests_needed = (total_lines_to_translate + safe_batch_size - 1) // safe_batch_size
		
		# Check if we can process all lines within the request limit
		if min_requests_needed > max_requests:
			if not allow_partial:
				print(f"[ERROR] Cannot process all {total_lines_to_translate} lines within {max_requests} request limit.", file=sys.stderr)
				print(f"[ERROR] Token limits require at least {min_requests_needed} requests to process all lines.", file=sys.stderr)
				print(f"[ERROR] No requests will be made to avoid partial processing.", file=sys.stderr)
				print(f"[SOLUTION] Use one of these options:", file=sys.stderr)
				print(f"  1. --max-requests {min_requests_needed}  (to process all lines)", file=sys.stderr)
				print(f"  2. --allow-partial  (to process only the first {max_requests * safe_batch_size} lines)", file=sys.stderr)
				return
			else:
				# Limit the lines to what can fit within the request limit
				max_lines_that_fit = max_requests * safe_batch_size
				print(f"[WARNING] Token limits require at least {min_requests_needed} requests to translate all {total_lines_to_translate} lines", file=sys.stderr)
				print(f"[WARNING] You specified {max_requests} requests with --allow-partial. Only the first {max_lines_that_fit} lines will be processed.", file=sys.stderr)
				
				# Truncate the lines to what fits within the request limit
				all_lines_to_translate = all_lines_to_translate[:max_lines_that_fit]
				total_lines_to_translate = len(all_lines_to_translate)
				print(f"[INFO] Reduced to {total_lines_to_translate} lines to fit within {max_requests} request limit", file=sys.stderr)
				
				# Recalculate with the reduced line count
				min_requests_needed = (total_lines_to_translate + safe_batch_size - 1) // safe_batch_size
		
		# Use maximum token efficiency: largest possible batches, minimum requests needed
		# Only use as many requests as actually needed, not the maximum allowed
		actual_requests_needed = min(min_requests_needed, max_requests)
		
		# Create both sequential and optimized batches
		sequential_batches = []
		for i in range(actual_requests_needed):
			start_idx = i * safe_batch_size
			end_idx = min(start_idx + safe_batch_size, len(all_lines_to_translate))
			if start_idx < len(all_lines_to_translate):
				batch = all_lines_to_translate[start_idx:end_idx]
				sequential_batches.append(batch)
		
		optimized_batches = optimize_token_distribution(all_lines_to_translate, actual_requests_needed, max_tokens=8000)
		
		# Ask user which batch plan to use
		print("", file=sys.stderr)
		print("[CHOICE] Which batch plan would you like to use?", file=sys.stderr)
		print(f"  1. Sequential: Uses {len(sequential_batches)} requests with variable token usage", file=sys.stderr)
		print(f"  2. Optimized: Uses {len(optimized_batches)} requests with balanced token distribution", file=sys.stderr)
		
		if auto_confirm:
			print("[INFO] Auto-confirmation enabled, using optimized batch plan...", file=sys.stderr)
			chosen_batches = optimized_batches
			plan_type = "optimized"
		else:
			try:
				choice = input("Enter your choice (1 for Sequential, 2 for Optimized, default is 2): ").strip()
				if choice == '1':
					chosen_batches = sequential_batches
					plan_type = "sequential"
					print("[INFO] Using sequential batch plan.", file=sys.stderr)
				else:
					chosen_batches = optimized_batches
					plan_type = "optimized"
					print("[INFO] Using optimized batch plan.", file=sys.stderr)
			except (KeyboardInterrupt, EOFError):
				print("\n[INFO] Translation cancelled by user.", file=sys.stderr)
				return
		
		print(f"[INFO] Will process {total_lines_to_translate} lines in {len(chosen_batches)} {plan_type} requests", file=sys.stderr)
		print(f"[INFO] Using {len(chosen_batches)} out of {max_requests} available requests", file=sys.stderr)
		
		# Initialize OpenAI client now that we're ready to process
		client = None
		used_llm = False
		import traceback
		try:
			client = get_openai_client()
		except Exception as e:
			print(f"[ERROR] Could not initialize LLM client: {e}", file=sys.stderr)
			traceback.print_exc(file=sys.stderr)
			raise RuntimeError(f"Failed to initialize LLM client.\nError: {e}")
		
		# Ask user for confirmation before proceeding with API requests
		print("", file=sys.stderr)
		if auto_confirm:
			print("[INFO] Auto-confirmation enabled, proceeding with translation...", file=sys.stderr)
		else:
			try:
				response = input("Do you want to proceed with the translation? (y/N): ").strip().lower()
				if response not in ['y', 'yes']:
					print("[INFO] Translation cancelled by user.", file=sys.stderr)
					return
			except KeyboardInterrupt:
				print("\n[INFO] Translation cancelled by user.", file=sys.stderr)
				return
			except EOFError:
				print("\n[INFO] Translation cancelled (no input received).", file=sys.stderr)
				return
			
			print("[INFO] Starting translation...", file=sys.stderr)
		
		# Process chosen batches
		requests_made = 0
		lines_processed = 0
		
		for i, batch in enumerate(chosen_batches):
			if requests_made >= len(chosen_batches):
				break
				
			estimated_tokens = estimate_prompt_tokens(batch)
			print(f"[INFO] Processing {plan_type} batch {requests_made + 1}: {len(batch)} lines (~{estimated_tokens} tokens)", file=sys.stderr)
			
			try:
				batch_translations = translate_batch(client, model, batch)
				used_llm = True
				requests_made += 1
				lines_processed += len(batch)
				
				# Update cache with new translations
				for original, translated in zip(batch, batch_translations):
					cache[original] = translated
				
				# Save cache periodically with backup for first update in this batch
				backup_needed = enable_backup and (requests_made == 1 or (requests_made % 10 == 0))
				save_cache(cache_path, cache, create_backup=backup_needed)
					
			except Exception as e:
				print(f"[ERROR] Batch translation failed on request {requests_made + 1}: {e}", file=sys.stderr)
				traceback.print_exc(file=sys.stderr)
				
				# Provide specific guidance for different error types
				if "tokens_limit_reached" in str(e) or "Request body too large" in str(e):
					print(f"[ERROR] Unexpected token limit error. Estimated tokens: {estimated_tokens}", file=sys.stderr)
					print(f"[SUGGESTION] The token estimation may be inaccurate. Try using --max-requests {max_requests * 2} for smaller batches.", file=sys.stderr)
				
				raise RuntimeError(f"Batch translation failed.\nError: {e}")
		
		# Report final statistics
		remaining_lines = total_lines_to_translate - lines_processed
		if remaining_lines > 0:
			print(f"[WARNING] {remaining_lines} lines not translated due to token limits or request limits.", file=sys.stderr)
			print(f"[INFO] Successfully processed {lines_processed}/{total_lines_to_translate} lines in {requests_made} requests.", file=sys.stderr)
		else:
			print(f"[INFO] Successfully processed all {lines_processed} lines in {requests_made} requests.", file=sys.stderr)

	# Now build translations for each essay using cache
	translations: List[List[str]] = []
	lines_used = 0
	for essay in essays:
		modern_lines: List[str] = []
		if max_lines is not None and lines_used >= max_lines:
			essay.lines = []
			translations.append([])
			continue
			
		remaining = max_lines - lines_used if max_lines is not None else None
		lines_iter = essay.lines[:remaining] if remaining is not None else essay.lines
		
		for line in lines_iter:
			lines_used += 1
			
			# For lines that should be skipped (titles, headers, blanks), use original
			if should_skip_translation(line):
				modern_lines.append(line)
			elif line in cache:
				modern_lines.append(cache[line])
			else:
				# Fallback: use original line if not translated (shouldn't happen unless we hit request limit)
				modern_lines.append(line if dry_run else f"[UNTRANSLATED] {line}")
				
		if max_lines is not None:
			essay.lines = essay.lines[:len(modern_lines)]
		translations.append(modern_lines)
		
		if max_lines is not None and lines_used >= max_lines:
			break

	save_cache(cache_path, cache, create_backup=enable_backup)
	if enable_backup:
		cleanup_old_backups(cache_path, keep_count=5)
	
	# Ask user for output format choice
	print("", file=sys.stderr)
	print("[OUTPUT] What output format would you like?", file=sys.stderr)
	print("  1. Side-by-side: Original and modern text in a comparison table", file=sys.stderr)
	print("  2. Translation-only: Only the modern translation text", file=sys.stderr)
	print("  3. Both: Generate both formats in separate files", file=sys.stderr)
	
	if auto_confirm:
		print("[INFO] Auto-confirmation enabled, generating both formats...", file=sys.stderr)
		output_choice = "3"
	else:
		try:
			output_choice = input("Enter your choice (1 for Side-by-side, 2 for Translation-only, 3 for Both, default is 1): ").strip()
			if not output_choice:
				output_choice = "1"
		except (KeyboardInterrupt, EOFError):
			print("\n[INFO] Using default side-by-side format.", file=sys.stderr)
			output_choice = "1"
	
	# Generate output files based on user choice
	output_path.parent.mkdir(parents=True, exist_ok=True)
	
	if output_choice in ["1", "3"]:  # Side-by-side format
		md = compile_markdown(essays, translations)
		output_path.write_text(md, encoding="utf-8")
		print(f"Wrote side-by-side format: {output_path}", file=sys.stderr)
	
	if output_choice in ["2", "3"]:  # Translation-only format
		# Create a different filename for translation-only
		translation_only_path = output_path.parent / "translated_fed_papers.md"
		md_translation = compile_translation_only_markdown(essays, translations)
		translation_only_path.write_text(md_translation, encoding="utf-8")
		print(f"Wrote translation-only format: {translation_only_path}", file=sys.stderr)

	# Only show LLM warning if there were actually lines that needed translation
	if not used_llm and total_lines_to_translate > 0:
		api_key = os.getenv("OPENAI_API_KEY")
		base_url = os.getenv("OPENAI_BASE_URL")
		model_env = os.getenv("OPENAI_MODEL")
		print("[WARNING] No LLM translations were performed.", file=sys.stderr)
		print(f"  OPENAI_API_KEY set: {'yes' if api_key else 'no'}", file=sys.stderr)
		if api_key:
			print(f"  OPENAI_API_KEY starts with: {api_key[:8]}...", file=sys.stderr)
		print(f"  OPENAI_BASE_URL: {base_url if base_url else '[default]'}", file=sys.stderr)
		print(f"  Model used: {model} (from env: {model_env if model_env else '[not set]'})", file=sys.stderr)
		print("  Possible causes: missing/invalid API key, wrong base URL, model not available, or network issues.", file=sys.stderr)


def translate_batch(client, model: str, lines: List[str]) -> List[str]:
	"""Translate a batch of lines into modern English with strict 1-to-1 mapping."""
	if not lines:
		return []
	
	# Create numbered input for clear 1-to-1 mapping
	numbered_lines = []
	for i, line in enumerate(lines, 1):
		if line.strip():  # Only number non-empty lines
			numbered_lines.append(f"{i}. {line}")
		else:
			numbered_lines.append(f"{i}. [EMPTY LINE]")
	
	input_text = "\n".join(numbered_lines)
	
	# Structured prompt to ensure 1-to-1 sentence mapping while preserving rhetorical power
	prompt = f"""Translate the following {len(lines)} sentences from 18th-century English to modern English while preserving the authors' passionate, persuasive tone.

CRITICAL REQUIREMENTS:
- You must return exactly {len(lines)} translations, one for each numbered input
- Maintain the exact same numbering (1, 2, 3, etc.)
- Do not combine, split, or skip any sentences
- If a line is "[EMPTY LINE]", respond with the same number and "[EMPTY LINE]"

TRANSLATION PRINCIPLES:
- Modernize vocabulary and grammar while PRESERVING the emotional intensity and rhetorical force
- Keep the authors' passionate conviction, urgency, and persuasive power
- Maintain dramatic phrases, strong assertions, and compelling arguments
- Preserve the sense of high stakes and historical importance
- Keep the political urgency and revolutionary spirit
- Retain emphatic language, warnings, and calls to action
- Modern readers should feel the same emotional impact as 18th-century readers

Example approach:
- "It has been frequently remarked..." → "It has often been observed..." (NOT "People have said...")
- "the general misfortune of mankind" → "a catastrophe for all humanity" (preserve the dramatic scope)
- Keep phrases like "formidable obstacles," "perverted ambition," "confusions of their country"

INPUT SENTENCES:
{input_text}

RESPONSE FORMAT - Exactly {len(lines)} numbered translations that preserve the authors' passionate voice:"""

	try:
		response = client.chat.completions.create(
			model=model,
			messages=[
				{"role": "system", "content": "You are a skilled translator specializing in preserving the passionate, persuasive voice of 18th-century political writers while modernizing their language. You excel at maintaining rhetorical power, emotional intensity, and the sense of urgency that made the Federalist Papers so compelling. You always maintain strict 1-to-1 sentence mapping and never add, remove, or combine sentences."},
				{"role": "user", "content": prompt}
			],
			temperature=0.4,  # Slightly higher for more creative preservation of passionate tone
			max_tokens=min(300 * len(lines), 32000),  # Cap at model limit (32768), leave some safety margin
		)
		
		response_text = response.choices[0].message.content.strip()
		
		# Parse the numbered response
		translations = []
		response_lines = response_text.split('\n')
		
		for i in range(1, len(lines) + 1):
			# Look for line starting with "i. "
			found = False
			for line in response_lines:
				if line.strip().startswith(f"{i}. "):
					translation = line.strip()[len(f"{i}. "):]
					if translation == "[EMPTY LINE]":
						translations.append("")
					else:
						translations.append(translation)
					found = True
					break
			
			if not found:
				# Fallback: use original line if translation not found
				print(f"[WARNING] Missing translation for line {i}, using original", file=sys.stderr)
				translations.append(lines[i-1])
		
		# Validate that we have the right number of translations
		if len(translations) != len(lines):
			raise RuntimeError(
				f"Batch translation count mismatch: expected {len(lines)} translations, got {len(translations)}.\nResponse: {response_text[:500]}..."
			)
		
		return translations
		
	except Exception as e:
		print(f"[ERROR] API call failed: {e}", file=sys.stderr)
		raise


def main(argv: Optional[List[str]] = None) -> int:
	here = Path(__file__).resolve()
	project_root = here.parent.parent
	default_input = (project_root / "fed_paper" / "fed_papers.txt").resolve()
	default_output = (project_root / "fed_paper" / "modern_fed_papers.md").resolve()
	default_cache = (project_root / "fed_paper" / ".translation_cache.json").resolve()

	parser = argparse.ArgumentParser(description="Translate Federalist Papers lines to modern English.")
	parser.add_argument(
		"--input",
		type=Path,
		default=default_input,
		help=f"Path to input txt (default: {default_input})",
	)
	parser.add_argument(
		"--output",
		type=Path,
		default=default_output,
		help=f"Path to output markdown (default: {default_output})",
	)
	parser.add_argument(
		"--cache",
		type=Path,
		default=default_cache,
		help=f"Path to translation cache (default: {default_cache})",
	)
	parser.add_argument(
		"--model",
		type=str,
		default=os.getenv("OPENAI_MODEL", "gpt-4o"),
		help="OpenAI model name (default: env OPENAI_MODEL or gpt-4o)",
	)
	parser.add_argument(
		"--dry-run",
		action="store_true",
		help="Do not call the API; copy original text as 'translations'",
	)
	parser.add_argument(
		"--max-lines",
		type=int,
		default=None,
		help="Limit number of lines processed across all essays (debug)",
	)
	parser.add_argument(
		"--max-essays",
		type=int,
		default=None,
		help="Limit number of essays to process (e.g., --max-essays 5 processes only the first 5 essays)",
	)
	parser.add_argument(
		"--max-requests",
		type=int,
		default=MAX_REQUESTS,
		help=f"Maximum number of API requests (default: {MAX_REQUESTS}). This is a strict limit - processing stops when reached.",
	)
	parser.add_argument(
		"--allow-partial",
		action="store_true",
		help="Allow processing even if max-requests limit prevents processing all lines. Without this flag, no requests are made if all lines cannot be processed within the limit.",
	)
	parser.add_argument(
		"--yes",
		action="store_true",
		help="Skip confirmation prompt and proceed automatically with translation",
	)
	parser.add_argument(
		"--no-backup",
		action="store_true",
		help="Disable automatic cache backup creation when new translations are added",
	)

	args = parser.parse_args(argv)

	try:
		run(
			input_path=args.input,
			output_path=args.output,
			cache_path=args.cache,
			model=args.model,
			dry_run=args.dry_run,
			max_lines=args.max_lines,
			max_essays=args.max_essays,
			max_requests=args.max_requests,
			allow_partial=args.allow_partial,
			auto_confirm=args.yes,
			enable_backup=not args.no_backup,
		)
	except Exception as e:
		print(f"Error: {e}", file=sys.stderr)
		return 1

	return 0


if __name__ == "__main__":
	raise SystemExit(main())
