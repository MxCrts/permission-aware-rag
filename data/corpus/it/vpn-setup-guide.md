---
id: it-vpn-guide
department: IT
title: VPN Setup Guide (TunnelGate)
author: IT Service Desk
date: 2025-08-11
version: "2.4"
access: [employee]
---
# VPN Setup Guide (TunnelGate)

## Install
The **TunnelGate** VPN client is pre-installed on all Corvane laptops. If it is missing, install it from the Software Center.

## Connect
1. Open TunnelGate and choose the portal **vpn.corvane.example**.
2. Sign in with your Corvane account.
3. Approve the MFA request in the Corvane Authenticator app.

## Troubleshooting
- "Gateway unreachable": check your internet connection, then try the backup portal vpn2.corvane.example.
- "MFA timeout": make sure your phone has the correct time and approve within 60 seconds.
- Still blocked: contact the IT Service Desk.

## Split tunnelling
Video conferencing traffic goes directly to the internet; all other traffic goes through the VPN.
