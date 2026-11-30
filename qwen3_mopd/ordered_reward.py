"""Strict final-answer reward for ordered math GRPO; legacy scorer unchanged."""
import re
from qwen3_mopd.math_grader import grade_math_answer,_extract_last_boxed

def compute_score(data_source,solution_str,ground_truth,extra_info=None,**kwargs):
 lines=[s.strip() for s in solution_str.splitlines() if s.strip()];last=lines[-1] if lines else ''
 marker=re.fullmatch(r'(?i)(?:final answer|answer|最终答案|答案)\s*[:：]\s*(.+)',last)
 surface=marker.group(1).strip() if marker else None
 if surface is None:
  tags=re.findall(r'<answer>\s*(.*?)\s*</answer>',solution_str,re.S|re.I)
  if tags:surface=tags[-1].strip()
  elif not re.search(r'无法确定|cannot (?:be )?determin|not enough information',last,re.I):surface=_extract_last_boxed(solution_str)
 if surface is None:return {'score':0.,'correct':0.,'answer_extracted':0.}
 for _ in range(6):
  prior=surface;surface=re.sub(r'(?i)^(?:final answer|answer|最终答案|答案)\s*[:：]\s*','',surface).strip()
  if surface.startswith('\\(') and surface.endswith('\\)'):surface=surface[2:-2].strip()
  surface=surface.strip('$').strip()
  b=re.fullmatch(r'\\boxed\{([^{}]+)\}',surface)
  if b:surface=b.group(1)
  if surface==prior:break
 # Once an explicit surface is isolated, give the legacy comparator only that surface.
 grade=grade_math_answer(str(ground_truth),'<answer>'+surface+'</answer>',prompt=(extra_info or {}).get('prompt'),symbolic=False)
 return {'score':float(grade.correct),'correct':float(grade.correct),'answer_extracted':1.}
