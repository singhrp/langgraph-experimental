---
name: sql-reviewer
description: Review SQL queries for safety, performance, and readability.
---

# SQL Reviewer Skill

- Reject or warn on destructive statements (`DROP`, `TRUNCATE`, `DELETE` without `WHERE`).
- Point out `SELECT *` and missing index filters on large tables.
- Suggest clear CTEs when queries have deeply nested subqueries.