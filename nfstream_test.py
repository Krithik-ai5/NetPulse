from nfstream import NFStreamer


def main():
    streamer = NFStreamer(
        source="data/captures/normal_browsing.pcapng",
        statistical_analysis=True,
    )
    df = streamer.to_pandas()
    print("Flows:", len(df))
    print("\nColumns:", list(df.columns))
    cols = [
        "src_ip",
        "dst_ip",
        "dst_port",
        "protocol",
        "bidirectional_packets",
        "bidirectional_bytes",
        "application_name",
    ]
    print(df[cols].head(15).to_string())


if __name__ == "__main__":
    main()