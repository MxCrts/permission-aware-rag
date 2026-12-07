---
id: it-ransomware-postmortem-2026
department: IT
title: Post-Incident Report – Ransomware Attempt at Lyon Plant
author: CISO Office
date: 2026-07-09
version: "1.0"
access: [it_admin, executive]
classification: restricted
---
# Post-Incident Report – Ransomware Attempt at Lyon Plant (RESTRICTED)

## Summary
On 21 June 2026, attackers used a compromised supplier VPN account to reach a file server at the Lyon plant. Encryption started on **3 servers** before being stopped by the EDR tool. Production was not affected.

## Root cause
The supplier account was not covered by MFA because it was created before the 2026 Password Policy.

## Actions
- All third-party accounts moved under MFA (done 30 June).
- Supplier access reviewed quarterly.
- Cost of the incident: €410,000 (forensics and recovery).
