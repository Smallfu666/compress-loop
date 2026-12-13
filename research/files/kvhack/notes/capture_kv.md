# Generic captured-KV proxy contract

Criteria: Capture two public-generic contexts with BF16 K/V, model/prompt revisions, shape and SHA256 metadata. These are calibration/proxy artifacts only, never independent validation or reference answers.

The first capture job completed in 33 s (0.55 SU), but its multi-GB artifact failed while pulling an archive through
the remote tar/SSH path and the remote run directory was subsequently cleaned. There is no usable capture from that
first job. The failure is an **instrument/packaging failure**, not a codec or model result.

This revision puts artifacts in the controller's persistent generic-cache area, outside the job checkout that generated
them. It also writes `capture_rc.txt` and the small manifest after each tensor check, so validation and pull reporting
no longer depends solely on a large package finishing atomically at one endpoint.

Captured tensors support cheap proposer-local experiments and are labelled as used development inputs. They must not
become held-out test claims. Public generic training text has no reference answer; questions, answers and validation
examples remain controller-only. Proposer output consists of the saved tensors and this manifest, never evaluation answers.
