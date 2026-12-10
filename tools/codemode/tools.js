// Capture the bridge before the model's script runs. Admission occurs before
// an RPC is queued, including calls the guest starts without awaiting.
(names, maxCalls) => {
    const rpc = host.rpc;
    delete globalThis.host;
    const tools = Object.create(null);
    let issued = 0;
    for (const name of names) {
        tools[name] = async (args = {}) => {
            if (issued >= maxCalls) throw new Error("codemode tool call limit reached");
            issued++;
            return rpc(name, args);
        };
    }
    Object.defineProperty(globalThis, "tools", {value: Object.freeze(tools)});
}
