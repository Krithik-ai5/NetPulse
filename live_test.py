import sys

from nfstream import NFStreamer


def main():
    iface = sys.argv[1]
    streamer = NFStreamer(
        source=iface, statistical_analysis=True, idle_timeout=5, active_timeout=15
    )
    print("Capturing on", iface, "- open a website now. Stops after 10 flows.")
    for i, flow in enumerate(streamer):
        print(i + 1, flow.src_ip, "->", flow.dst_ip, flow.dst_port,
              flow.application_name, flow.bidirectional_packets, "packets")
        if i >= 9:
            break


if __name__ == "__main__":
    main()