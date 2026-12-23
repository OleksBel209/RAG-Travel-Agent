import ingest
import serve


def main():
    print("[main] starting pipeline", flush=True)
    ingest.main()
    print("[main] pipeline finished", flush=True)
    serve.main()


if __name__ == "__main__":
    main()
