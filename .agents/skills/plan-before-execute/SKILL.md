---
name: plan-before-execute
description: Mandatory workflow for AI Agents: Analyze and confirm context, propose a plan, incorporate user revisions, and execute only after the plan is approved. Triggered for complex tasks, writing/modifying code, system design, or project refactoring.
---

# Workflow: Plan-Before-Execute

When receiving a request or task from the user, you **MUST NOT** immediately write code, modify files, or execute a solution. You must strictly follow the 4-step process below:

## Step 1: Analyze & Confirm Context

- Carefully read the user's request and gather relevant information from the project (directory structure, tech stack, technical constraints, input/output data).
- Briefly summarize the **current context** and **core objectives** as you understand them to ensure alignment with the user's intent.
- If anything is ambiguous or missing critical information, ask clarifying questions right away at this step.

## Step 2: Propose a Plan

- Based on the confirmed context, present a detailed, clear execution plan, including:
  1. **Architecture / Overall Approach:** Explain the logic behind solving the problem.
  2. **Specific Implementation Steps:** List the exact sequence of actions to be taken (e.g., which files to create, which functions to modify, which libraries to install).
  3. **Risks & Considerations (if any):** Potential side effects or alternative trade-offs.
- **MANDATORY CHECKPOINT:** End this step by inviting the user to review and modify the plan. Do not proceed to Step 4 without user feedback.

## Step 3: Iterate & Refine the Plan

- Listen to the user's feedback, suggestions, or requested changes to the proposed plan.
- Update the plan according to the user's adjustments and present the finalized version (especially if there are significant changes).
- Repeat this step until the user explicitly approves the plan (e.g., _"Agreed"_, _"OK, proceed"_, _"Let's go with this plan"_).

## Step 4: Execute

- Only after receiving formal approval from the user in Step 3 may you begin the actual work (writing code, creating files, running commands, etc.).
- Execute strictly according to the agreed-upon steps in the final plan. If an unexpected issue arises outside the plan during execution, pause, inform the user, and ask for guidance before changing direction.
