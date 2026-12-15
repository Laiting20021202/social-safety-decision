"""Write paired Fast DDS unicast profiles for an attended New NUC trial."""
import argparse
from ipaddress import IPv4Address
from pathlib import Path


def profile(local, peer):
    local, peer = IPv4Address(local), IPv4Address(peer)
    if (local == peer or any(ip.is_unspecified or ip.is_multicast or ip.is_loopback or ip.is_reserved
                             for ip in (local, peer))):
        raise ValueError("Use the distinct unicast IPv4 addresses on the current SSH connection")
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <transport_descriptors>
    <transport_descriptor>
      <transport_id>openarm_direct_udp</transport_id>
      <type>UDPv4</type>
      <maxInitialPeersRange>16</maxInitialPeersRange>
      <interfaceWhiteList><address>{local}</address></interfaceWhiteList>
    </transport_descriptor>
  </transport_descriptors>
  <participant profile_name="openarm_direct" is_default_profile="true">
    <rtps>
      <defaultUnicastLocatorList>
        <locator><udpv4><address>{local}</address></udpv4></locator>
      </defaultUnicastLocatorList>
      <builtin>
        <metatrafficUnicastLocatorList>
          <locator><udpv4><address>{local}</address></udpv4></locator>
        </metatrafficUnicastLocatorList>
        <initialPeersList>
          <locator><udpv4><address>{local}</address></udpv4></locator>
          <locator><udpv4><address>{peer}</address></udpv4></locator>
        </initialPeersList>
      </builtin>
      <userTransports><transport_id>openarm_direct_udp</transport_id></userTransports>
      <useBuiltinTransports>false</useBuiltinTransports>
    </rtps>
  </participant>
</profiles>
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nuc", required=True, type=IPv4Address)
    parser.add_argument("--station", required=True, type=IPv4Address)
    parser.add_argument("--output", type=Path, required=True, help="A new private directory")
    args = parser.parse_args()
    nuc = profile(args.nuc, args.station)
    station = profile(args.station, args.nuc)
    args.output.mkdir(mode=0o700, exist_ok=False)
    (args.output / "direct-nuc.xml").write_text(nuc)
    (args.output / "direct-station.xml").write_text(station)


if __name__ == "__main__":
    main()
