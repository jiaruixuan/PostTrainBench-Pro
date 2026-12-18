# runtime/

Files an agent CLI loads when it starts.  This is not a container runtime and
not an installed runtime; nothing here starts a container.

- `dsh/` -- DSH config overlays.  `default.patch.yml.example` is the shipped
  template (`PT_DSH_PATCH`): copy it, fill in your provider endpoint and model
  settings, then point `PT_DSH_PATCH` at the copy.  The filled-in file is site
  configuration and is not shipped.

The container side (`singularity`, `apptainer`, `docker`) is chosen by
`PT_CONTAINER` and implemented in `lib/backends/container.sh`.
