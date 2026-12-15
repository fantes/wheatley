# JSSP is handled as a special case of PSP

Job-shop scheduling (the subject of the CPAIOR 2024 paper) is a special case of resource-constrained project scheduling, so we deleted the `jssp/` code and solve JSSP problems with the `psp` Domain instead. Taillard instances, including the extended format with uncertain durations, are loaded as PSP Problems by `TaillardRcpsp`, which keeps the paper's benchmarks reproducible without maintaining a second, parallel stack.
