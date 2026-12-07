CLANG ?= clang
BPFTOOL ?= bpftool

all: bench_confcc_ebpf

bench_confcc_ebpf: bench_confcc_ebpf.c
	gcc -O2 -Wall $< -o $@ -lm

bpf: tcp_confcc.bpf.c
	$(CLANG) -O2 -g -target bpf -D__TARGET_ARCH_x86 -c $< -o tcp_confcc.bpf.o

load: bpf
	sudo $(BPFTOOL) struct_ops register tcp_confcc.bpf.o

clean:
	rm -f bench_confcc_ebpf tcp_confcc.bpf.o
