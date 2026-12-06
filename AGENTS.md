# Repository conventions

- Use `hacosi` as the Git author and committer. Preserve the user's configured
  email. Never commit as Codex or add an AI co-author trailer.
- Use `hs/board-belief-prior` for the board-belief work.
- Keep replay datasets, checkpoints, and run logs out of Git.
- Run cluster preprocessing and training through Slurm, not on the login node.
- For belief learning, inputs contain only the player's observations through the
  current ply and their own previous moves. Hidden truth is a label only. Never
  insert the true board into candidate sets to improve reported coverage.
- Report missing-candidate coverage separately from conditional ranking metrics.
