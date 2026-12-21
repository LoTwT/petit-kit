import { mount } from "nsh";
import { PetitApp } from "./src/PetitApp";

export { PetitApp };

function App() {
  return <PetitApp />;
}

mount(App);
