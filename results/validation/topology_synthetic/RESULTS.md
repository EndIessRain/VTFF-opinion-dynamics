# Synthetic-topology nine-model comparison

N = 1000, mean degree about 8, gamma = 0.3 for every network (value of the Holme-Kim benchmark); other parameters as in the main comparison. Networks and initial conditions are regenerated for every seed.
Signatures are judged with run_topology_matrix.signature_checklist (G/L on Louvain communities, as for the real topologies).

## Networks (mean over seeds)

| generator | description | mean degree | clustering |
|---|---|---:|---:|
| hk | Holme-Kim (m=4, p_triad=0.3) | 7.96 | 0.151 |
| ba | Barabasi-Albert (m=4) | 7.97 | 0.034 |
| er | Erdos-Renyi (p=8/(N-1), small components attached to the largest) | 7.98 | 0.008 |
| ws | Watts-Strogatz (k=8, p_rewire=0.1, connected) | 8.00 | 0.476 |

## VTFF

| generator | runs | fission runs | first fission t0 | G/L (components) | G/L (Louvain) | components |
|---|---:|---:|---|---|---|---|
| hk | 20 | 20 | 45.0 +/- 6.9 | 60.86 +/- 16.09 | 60.92 +/- 16.10 | 2.0 |
| ba | 20 | 20 | 45.0 +/- 5.1 | 57.01 +/- 15.00 | 57.02 +/- 15.00 | 2.0 |
| er | 20 | 20 | 48.0 +/- 4.1 | 66.48 +/- 11.93 | 66.48 +/- 11.93 | 2.0 |
| ws | 20 | 20 | 44.0 +/- 5.0 | 68.09 +/- 9.39 | 69.65 +/- 9.49 | 2.0 |

## Four-signature checklist

| generator | model | runs | B | C | V | D | all four |
|---|---|---:|---|---|---|---|---|
| hk | VTFF | 20 | yes | yes | yes | yes | yes |
| hk | DW | 20 | no | no | no | no | no |
| hk | HK | 20 | no | no | no | no | no |
| hk | HN | 20 | no | no | no | no | no |
| hk | KB | 20 | no | no | no | no | no |
| hk | FJ | 20 | no | no | no | no | no |
| hk | Baumann | 20 | no | no | no | no | no |
| hk | Sasahara | 20 | no | no | no | no | no |
| hk | Sasahara+field | 20 | no | yes | no | no | no |
| ba | VTFF | 20 | yes | yes | yes | yes | yes |
| ba | DW | 20 | no | no | no | no | no |
| ba | HK | 20 | no | no | no | no | no |
| ba | HN | 20 | no | no | no | no | no |
| ba | KB | 20 | no | no | no | no | no |
| ba | FJ | 20 | no | no | no | no | no |
| ba | Baumann | 20 | no | no | no | no | no |
| ba | Sasahara | 20 | no | no | no | no | no |
| ba | Sasahara+field | 20 | no | yes | no | no | no |
| er | VTFF | 20 | yes | yes | yes | yes | yes |
| er | DW | 20 | no | no | no | no | no |
| er | HK | 20 | no | no | no | no | no |
| er | HN | 20 | no | no | no | no | no |
| er | KB | 20 | no | no | no | no | no |
| er | FJ | 20 | no | no | no | no | no |
| er | Baumann | 20 | no | no | no | no | no |
| er | Sasahara | 20 | no | no | no | no | no |
| er | Sasahara+field | 20 | no | yes | no | no | no |
| ws | VTFF | 20 | yes | yes | yes | yes | yes |
| ws | DW | 20 | no | no | no | no | no |
| ws | HK | 20 | no | no | no | no | no |
| ws | HN | 20 | no | no | no | no | no |
| ws | KB | 20 | no | no | no | no | no |
| ws | FJ | 20 | no | no | no | no | no |
| ws | Baumann | 20 | no | no | no | no | no |
| ws | Sasahara | 20 | no | no | no | no | no |
| ws | Sasahara+field | 20 | no | yes | no | no | no |
