import sys

from nfstream import NFStreamer


def main():
    pcap, out = sys.argv[1], sys.argv[2]
    df = NFStreamer(source=pcap, statistical_analysis=True).to_pandas()
    df.to_csv(out, index=False)
    print(len(df), "flows written")


if __name__ == "__main__":
    main()