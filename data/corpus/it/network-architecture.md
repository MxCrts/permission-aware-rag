---
id: it-network-architecture
department: IT
title: Network Architecture Overview
author: IT Infrastructure
date: 2025-12-08
version: "1.4"
access: [it]
---
# Network Architecture Overview

## Sites
Eleven sites are connected through an SD-WAN with two internet links per site. The Lyon and Wrocław data centres host core systems.

## Segmentation
Office, production (OT) and guest networks are separated in distinct VLANs. Traffic between OT and office networks passes through an industrial firewall with an allow-list.

## Remote access
Remote access goes through TunnelGate VPN gateways in Lyon and Wrocław.
